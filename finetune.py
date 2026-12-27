"""Dedicated CLI for full Qwen3 fine-tuning on Music4All next-track examples."""

import argparse
import json
import re

import torch

from main import CATALOGUES, catalogue_options
from script.common import IDS, OUTPUT, config
from script.experiment import load_inputs
from script.finetune.pipeline import execute
from script.settings import catalogue_options as resolve_catalogue
from script.settings import merge, positive, read_config, split_file

DEFAULT = "qwen3_finetune"


def parser():
    cli = argparse.ArgumentParser(description="Qwen3 のフルファインチューニングによる次曲推薦")
    cli.add_argument("command", choices=("check", "train", "predict", "evaluate", "run"))
    cli.add_argument("-c", "--config", default=DEFAULT, help="config/model 内の設定名または YAML パス")
    cli.add_argument("--name", help="保存先の実験名")
    cli.add_argument("--min-history", type=int, help="test 集計時の最低先行曲数")
    catalogue_options(cli)
    cli.add_argument("--ids", choices=CATALOGUES)
    cli.add_argument("--semantic-ids", metavar="JSONL")
    return cli


def settings(args):
    path, data = read_config(args.config)
    defaults = config(DEFAULT)
    name = args.name or data.get("name", path.stem)
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise ValueError("Invalid experiment name")
    minimum = args.min_history if args.min_history is not None else data.get("min_history", 1)
    minimums = positive(minimum if isinstance(minimum, list) else [minimum], "min_history")
    source, backend, custom = resolve_catalogue(args, data, path)
    unknown = data.keys() - {"name", "min_history", "experiment", "qwen3"}
    if unknown:
        raise ValueError(f"Unknown fine-tuning settings: {unknown}")
    shared = config("experiment")
    base = merge(shared, defaults["experiment"], "experiment")
    experiment = merge(base, data.get("experiment", {}), "experiment")
    model = merge(defaults["qwen3"], data.get("qwen3", {}), "qwen3")
    if model["optimizer"] not in ("adamw", "adafactor"):
        raise ValueError("optimizer must be adamw or adafactor")
    if model["precision"] not in ("auto", "bf16", "fp32"):
        raise ValueError("precision must be auto, bf16 or fp32")
    if model["beam_size"] < max(experiment["ks"]):
        raise ValueError("beam_size must be at least max(ks)")
    selection = {"semantic_ids": str(custom)} if custom else {"summary": source, "embedding": backend}
    snapshot = {"name": name, **selection, "min_history": minimums,
                "experiment": experiment, "qwen3": model}
    ids = custom or IDS / source / backend / "semantic_ids.jsonl"
    return snapshot, split_file(experiment, shared), ids


def run(args):
    snapshot, split_path, ids = settings(args)
    cfg = {**snapshot["experiment"], **snapshot["qwen3"]}
    target = cfg["device"]
    if target == "auto":
        target = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(target)
    bf16 = device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if args.command in ("run", "train") and cfg["precision"] == "bf16" and not bf16:
        raise ValueError("bf16 requires a compatible CUDA device")
    dtype = torch.bfloat16 if bf16 and cfg["precision"] != "fp32" else torch.float32
    data = load_inputs(split_path, cfg, ids)
    split, catalog, inputs = data
    folder = OUTPUT / "finetune" / snapshot["name"]
    if "semantic_ids" in snapshot:
        folder = folder / "custom" / inputs["semantic_ids_sha256"][:16]
    else:
        folder = folder / snapshot["summary"] / snapshot["embedding"]
    minimums = snapshot["min_history"]
    if args.command == "check":
        return {"config": snapshot, "split": str(split_path), "semantic_ids": str(ids), **inputs,
                "tracks": len(split.tracks), "levels": catalog.level_sizes,
                "train": len(split.targets("train")), "validation": len(split.targets("validation")),
                "test_predictions": len(split.targets("test")),
                "test": {m: len(split.targets("test", m)) for m in minimums},
                "device": str(device), "training_dtype": str(dtype),
                "effective_batch_size": cfg["batch_size"] * cfg["gradient_accumulation_steps"],
                "output": str(folder)}
    if args.command in ("run", "evaluate") and not len(split.targets("test", max(minimums))):
        raise ValueError("No eligible test queries for the requested minimum history")
    print(folder, flush=True)
    return execute(args.command, folder, snapshot, data, device, dtype)


if __name__ == "__main__":
    cli = parser()
    try:
        print(json.dumps(run(cli.parse_args()), ensure_ascii=False, indent=2))
    except (ValueError, OSError, FloatingPointError) as error:
        cli.error(str(error))
