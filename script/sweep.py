"""Run TIGER conditions in isolated processes and collect comparable test scores."""

import csv
import json
import multiprocessing
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace

import torch

from .common import atomic
from .experiment import load_data, run_model

worker_data = None


def init_worker(plan, inputs, jobs):
    # Load the large arrays once per process, without pickling them for every trial.
    global worker_data
    torch.set_num_threads(max(1, torch.get_num_threads() // jobs))
    worker_data = load_data(plan, verified=inputs)


def run_trial(command, plan, folder, data=None):
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{folder.parent.name}  {folder / 'run.log'}", flush=True)
    with ((folder / "run.log").open("a", encoding="utf-8", buffering=1) as log,
          redirect_stdout(log), redirect_stderr(log)):
        try:
            # A shorter schedule must not silently report a later checkpoint.
            history = folder / "training.json"
            if command == "evaluate" or history.exists():
                saved = json.loads(history.read_text(encoding="utf-8"))
                cfg = plan.model_config("tiger")
                if saved["epochs"] > cfg["epochs"] or saved["patience"] != cfg["patience"]:
                    raise ValueError("Incompatible training schedule. Use a new condition name or --output.")
            report, scores = run_model(command, plan, "tiger", folder,
                                       data if data is not None else worker_data)
            if command == "evaluate":
                report = saved
            return report, {row["min_history"]: row for row in scores.values()}
        except Exception:
            traceback.print_exc()
            raise


def parameters(options):
    return {**{k: v for k, v in options.items() if k != "architecture"},
            **options["architecture"]}


def write_comparison(path, rows, columns, metrics):
    # Compare the same test population even when the reference finishes last.
    baseline = {}
    measures = ["best_loss", *metrics]
    with atomic(path) as stream:
        fields = [*columns, "baseline", *(f"delta_{key}" for key in measures)]
        fields.extend(key for key in rows[0] if key not in columns)
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            first = baseline.setdefault(row["min_history"], row)
            differences = {}
            if row["status"] == first["status"] == "ok":
                differences = {f"delta_{k}": row[k] - first[k] for k in measures}
            writer.writerow({**row, "baseline": first["condition"], **differences})


def compare(command, plan, base, data, jobs):
    jobs = min(jobs, len(plan.variants))
    path = base / "comparison.csv"
    metrics = [f"{metric}@{k}" for k in plan.sections["experiment"]["ks"]
               for metric in ("Recall", "NDCG", "CatalogCoverage")]
    trials = {}
    rows = {}
    for name, options in plan.variants.items():
        trial = replace(plan, sections={**plan.sections, "tiger": options}, variants={})
        trials[name] = (command, trial, base / name / "tiger")
        rows[name] = [
            {"condition": name, "min_history": minimum, "status": "pending",
             **parameters(options), "epochs_trained": None, "best_epoch": None,
             "best_loss": None, "users": None, "queries": None, **dict.fromkeys(metrics), "error": ""}
            for minimum in plan.minimums
        ]

    # Preserve YAML order, even if parallel jobs finish in a different order.
    table = [row for group in rows.values() for row in group]
    varying = [key for key in parameters(next(iter(plan.variants.values())))
               if len({row[key] for row in table}) > 1]
    columns = ["condition", *varying, "min_history", "status", "best_epoch", "best_loss",
               "users", "queries", *metrics]
    write_comparison(path, table, columns, metrics)
    print(f"TIGER  conditions={len(trials)}  jobs={jobs}  {path}", flush=True)
    failed = 0

    def collect(name, future=None):
        nonlocal failed
        try:
            report, scores = future.result() if future else run_trial(*trials[name], data)
            for row in rows[name]:
                score = scores[row["min_history"]]
                row.update(status="ok", epochs_trained=report["epochs"],
                           best_epoch=report["best_epoch"], best_loss=report["best_loss"],
                           users=score["users"], queries=score["queries"],
                           **{key: score[key] for key in metrics})
            print(f"{name}  best_epoch={report['best_epoch']}  best_loss={report['best_loss']:.6f}",
                  flush=True)
        except Exception as exc:
            failed += 1
            message = f"{type(exc).__name__}: {exc}"
            for row in rows[name]:
                row.update(status="failed", error=message)
            print(f"{name}  {message}", flush=True)
        write_comparison(path, table, columns, metrics)

    if jobs == 1:
        for name in trials:
            collect(name)
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=init_worker, initargs=(plan, data[2], jobs)) as pool:
            pending = {pool.submit(run_trial, *args): name for name, args in trials.items()}
            for future in as_completed(pending):
                collect(pending[future], future)

    return {"file": str(path), "failed": failed, "rows": table, "columns": columns}


def print_comparison(result):
    def display(key, value):
        if value is None:
            return "-"
        return f"{value:.6f}" if key == "best_loss" or "@" in key else str(value)

    columns = result["columns"]
    lines = [columns] + [[display(k, row[k]) for k in columns] for row in result["rows"]]
    widths = [max(map(len, values)) for values in zip(*lines)]
    for line in lines:
        print("  ".join(value.ljust(width) for value, width in zip(line, widths)))
    print(result["file"])
