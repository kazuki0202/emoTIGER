"""Experiment settings, provenance and model dispatch."""

import warnings
from contextlib import contextmanager

import torch

from .common import PROMPTS, RAW, RECOMMENDATIONS, digest
from .evaluation import test_model
from .history import Split, prepare
from .models.tiger import SemanticCatalog
from .training import train


def _device(device: str, method: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if method == "gru4rec" and torch.version.cuda and torch.backends.cudnn.enabled and any(
        torch.cuda.get_device_capability(index) < (7, 5) for index in range(torch.cuda.device_count())
    ):
        try:
            # PyTorch may raise on the first query and return its cached version on later calls.
            incompatible = (torch.backends.cudnn.version() or 0) >= 91100
        except RuntimeError as error:
            if "is not compatible with devices with SM < 7.5" not in str(error):
                raise
            incompatible = True
        if incompatible:
            warnings.warn(
                "GRU4Rec is using CPU because a visible CUDA device has SM < 7.5, which cuDNN 9.11+ "
                "does not support. To use CUDA, expose only compatible GPUs via CUDA_VISIBLE_DEVICES.",
                stacklevel=2,
            )
            return torch.device("cpu")
    return torch.device("cuda")


def load_data(plan, verified=None):
    """Prepare once in the parent. Workers must load the exact same files."""
    return load_inputs(plan.split_path, plan.sections["experiment"], plan.id_file, verified)


def load_inputs(split_path, cfg, path, verified=None):
    if not path.is_file():
        raise ValueError(f"Missing Semantic IDs at {path}. Run ids with the same config and catalogue.")
    if verified is None and not split_path.exists():
        prepare(path=split_path, cfg=cfg)
    split = Split.load(split_path, cfg=cfg)
    if verified is None:
        for filename, key in (("listening_history.csv", "history_sha256"),
                              ("id_information.csv", "catalogue_sha256")):
            if digest(RAW / filename) != split.settings[key]:
                raise ValueError(f"{filename} changed. Run prepare with the same config.")
    catalog = SemanticCatalog.load(path)
    if set(split.tracks.tolist()) != catalog.track_to_codes.keys():
        raise ValueError("Semantic IDs must cover exactly the tracks in the shared split")
    inputs = {"split_sha256": digest(split_path), "semantic_ids_sha256": digest(path)}
    if verified is not None and inputs != verified:
        raise ValueError("Split or Semantic IDs changed during the sweep")
    return split, catalog, inputs


@contextmanager
def colab_runtime(enabled: bool, device: torch.device):
    """Enable Ampere/Ada Tensor Core TF32 and cuDNN autotuning in Colab mode only."""
    if not enabled or device.type != "cuda":
        yield
        return
    previous_matmul = torch.get_float32_matmul_precision()
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    previous_benchmark = torch.backends.cudnn.benchmark
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous_matmul)
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
        torch.backends.cudnn.benchmark = previous_benchmark


def execute(command, method, cfg, folder, data, minimum=1, *, colab=False):
    split, catalog, inputs = data
    if not cfg["ks"] or min(cfg["ks"]) < 1 or cfg.get("beam_size", max(cfg["ks"])) < max(cfg["ks"]):
        raise ValueError("Use positive cutoffs and a beam at least as wide as the largest cutoff")
    if cfg["batch_size"] < 1 or cfg.get("negatives", 1) < 1:
        raise ValueError("Batch size and negative count must be positive")
    adjustable = {"epochs", "patience", "device", "ks", "beam_size"}
    identity = {"method": method, **inputs, "validation_targets": "all_session_next_tracks_v1",
                "training": {key: value for key, value in cfg.items() if key not in adjustable}}
    if method == "p5":
        identity["prompts"] = {p.name: digest(p) for p in PROMPTS.glob("p5_*.txt")}
    device = _device(cfg["device"], method)
    args = (folder, identity, method, cfg, split, catalog, device)
    extra = {"colab": True} if colab else {}
    with colab_runtime(colab, device):
        if command in ("run", "train"):
            report = train(*args, **extra)
            if command == "train":
                return report
        return test_model(*args, minimum=minimum, predict_only=command == "predict", **extra)


def run_model(command, plan, method, folder, data):
    cfg = plan.model_config(method)
    print(f"{method}  {folder}", flush=True)
    report = None
    if command in ("run", "train"):
        report = execute("train", method, cfg, folder, data, colab=plan.colab)
        plan.save(folder, method)
        if command == "train":
            return report, {method: report}
    if command == "predict":
        return report, {method: execute("predict", method, cfg, folder, data, colab=plan.colab)}
    scores = execute("evaluate", method, cfg, folder, data, plan.minimums, colab=plan.colab)
    results = {}
    for minimum, score in scores.items():
        label = method if len(plan.minimums) == 1 else f"{method}/min{minimum}"
        results[label] = score
        plan.save(folder / f"min{minimum}", method, minimum)
    return report, results


def run(command, plan, output=None, jobs=1):
    data = load_data(plan)
    split, catalog, inputs = data
    base = RECOMMENDATIONS / plan.name
    if plan.custom_ids:
        base = base / "custom" / inputs["semantic_ids_sha256"][:16]
    else:
        base = base / plan.source / plan.backend
    if output is not None:
        base = output.expanduser().resolve()
        if base.exists() and not base.is_dir():
            raise ValueError(f"--output must be a directory: {base}")
    counts = {str(n): len(split.targets("test", n)) for n in plan.minimums}
    if command == "check":
        sweep = {}
        if plan.variants:
            sweep = {"jobs": min(jobs, len(plan.variants)), "conditions": len(plan.variants),
                     "comparison": str(base / "comparison.csv"), "sweep": plan.variants}
        colab_flag = {"colab": True} if plan.colab else {}
        return {**colab_flag, **sweep, "config": plan.snapshot(), "semantic_ids": str(plan.id_file),
                "semantic_ids_sha256": inputs["semantic_ids_sha256"],
                "split": str(plan.split_path), "output": str(base),
                "tracks": len(catalog.track_to_codes), "levels": catalog.level_sizes,
                "users": len(split.users), "train": len(split.targets("train")),
                "validation": len(split.targets("validation")),
                "test_predictions": len(split.targets("test")),
                "test": next(iter(counts.values())) if len(counts) == 1 else counts}
    if command not in ("train", "predict") and not all(counts.values()):
        raise ValueError(f"No eligible test users for one or more history lengths: {counts}")
    if plan.variants:
        from .sweep import compare
        return compare(command, plan, base, data, jobs)
    results = {}
    for method in plan.methods:
        _, scores = run_model(command, plan, method, base / method, data)
        results.update(scores)
    return results
