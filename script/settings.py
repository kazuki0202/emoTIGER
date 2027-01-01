"""Resolve one experiment from built-in defaults, a YAML file and CLI overrides."""

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import product
from pathlib import Path

import yaml

from .common import EMBEDDINGS, IDS, ROOT, SPLIT, SUMMARIES, atomic, config
from .history import timestamp

MODELS = ("tiger", "sasrec", "gru4rec", "p5")
SOURCES = ("qwen", "gemma", "voxtral")
BACKENDS = ("flant5xl", "openai")
SECTIONS = ("experiment", *MODELS, "embeddings", "rq_kmeans", "summarize")
SCHEDULE = ("epochs", "patience", "weight_decay", "clip_grad_norm", "device")


def selection(args):
    """Decode legacy --ids and positional ids arguments."""
    legacy = getattr(args, "ids", None)
    embedding = getattr(args, "embedding", None)
    if legacy and embedding:
        raise ValueError("Choose either --embedding or a catalogue name")
    if legacy and legacy.startswith("metadata-"):
        if args.summary:
            raise ValueError("Metadata catalogues do not use a summary model")
        return "metadata", legacy.removeprefix("metadata-")
    return args.summary or "qwen", embedding or legacy or "flant5xl"


def read_config(value):
    path = Path(value).expanduser()
    if not path.suffix:
        path = path.with_suffix(".yaml")
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("--config requires a .yaml or .yml file")
    for candidate in (path, ROOT / path, ROOT / "config" / "model" / path):
        resolved = candidate.resolve()
        if resolved.suffix.lower() in (".yaml", ".yml") and resolved.is_file():
            try:
                data = yaml.safe_load(resolved.read_text(encoding="utf-8-sig"))
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in {resolved}: {exc}") from exc
            if not isinstance(data, dict) or not data:
                raise ValueError(f"Expected a non-empty YAML mapping in {resolved}")
            return resolved, data
    raise ValueError(f"Config file not found: {path}")


def positive(values, field):
    if (not isinstance(values, list) or not values
            or any(type(v) is not int or v < 1 for v in values) or len(set(values)) != len(values)):
        raise ValueError(f"{field} requires distinct positive integers")
    return values


def merge(defaults, changes, prefix):
    """Merge nested model parameters without silently accepting misspelled keys."""
    if not isinstance(changes, dict):
        raise ValueError(f"{prefix} must be a mapping")
    result = defaults.copy()
    for key, value in changes.items():
        label = f"{prefix}.{key}"
        if key not in defaults:
            raise ValueError(f"Unknown setting {label}")
        old = defaults[key]
        if isinstance(old, dict):
            value = merge(old, value, label)
        elif isinstance(old, list):
            positive(value, label)
        elif isinstance(old, float):
            if isinstance(value, bool):
                raise ValueError(f"Invalid {label}")
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{label} requires a number") from None
            if not math.isfinite(value) or value < 0 or (key == "dropout" and value >= 1):
                raise ValueError(f"Invalid {label}")
            if key in ("learning_rate", "clip_grad_norm") and not value:
                raise ValueError(f"{label} must be positive")
        elif key in ("validation_start", "test_start"):
            if isinstance(value, (datetime, date)):
                value = value.isoformat().replace("+00:00", "Z")
            if not isinstance(value, str):
                raise ValueError(f"Invalid timestamp for {label}")
        elif key == "max_examples":
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{label} must be positive or null")
        elif type(old) is int:
            if type(value) is not int or value < (0 if key in ("patience", "seed", "shuffle_buffer") else 1):
                raise ValueError(f"Invalid integer for {label}")
        elif old is None:
            if value is not None and not isinstance(value, str):
                raise ValueError(f"Expected text or null for {label}")
        elif type(value) is not type(old) or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Invalid value for {label}")
        result[key] = value
    return result


def fingerprint(settings):
    raw = json.dumps(settings, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class Plan:
    name: str
    methods: list
    minimums: list
    source: str
    backend: str
    sections: dict
    custom_ids: Path | None
    split_path: Path
    summary_file: Path
    embedding_dir: Path
    id_file: Path
    variants: dict = field(default_factory=dict)
    colab: bool = False

    def model_config(self, method):
        return {**self.sections["experiment"], **self.sections[method]}

    def snapshot(self, method=None):
        selected = self.methods if method is None else [method]
        selection = ({"semantic_ids": str(self.custom_ids)} if self.custom_ids else
                     {"summary": self.source, "embedding": self.backend})
        return {"name": self.name, "models": selected, **selection,
                "min_history": self.minimums if len(self.minimums) > 1 else self.minimums[0],
                **{k: v for k, v in self.sections.items() if k not in MODELS or k in selected}}

    def save(self, folder, method, minimum=None):
        snapshot = self.snapshot(method)
        if minimum is not None:
            snapshot["min_history"] = minimum
        with atomic(folder / "config.yaml") as stream:
            yaml.safe_dump(snapshot, stream, allow_unicode=True, sort_keys=False)


def resolve_ids(value, parent):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("semantic_ids must be a JSONL path")
    path = Path(value).expanduser()
    for base in (ROOT, parent, Path.cwd(), IDS):
        candidate = (base / path).resolve()
        if candidate.is_dir():
            candidate = (candidate / "semantic_ids.jsonl").resolve()
        if candidate.suffix.lower() == ".jsonl" and candidate.is_file():
            return candidate
    raise ValueError(f"Semantic ID JSONL not found: {path}")


def run_options(args, data, path):
    configured_name = data.pop("name", None)
    name = getattr(args, "name", None) or configured_name or (
        re.sub(r"[^\w-]+", "_", path.stem) if path else "default")
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise ValueError("Invalid experiment name")
    if data.get("model") in (*MODELS, "all"):
        data["models"] = data.pop("model")
    methods = data.pop("models", path.stem if path and path.stem in MODELS else "tiger")
    if isinstance(methods, dict):
        for method, params in methods.items():
            if method not in MODELS or method in data:
                raise ValueError(f"Unknown or repeated model {method}")
            data[method] = params
        methods = list(methods)
    methods = getattr(args, "model", None) or methods
    if isinstance(methods, str):
        methods = list(MODELS) if methods == "all" else [methods]
    if (not isinstance(methods, list) or not methods or any(m not in MODELS for m in methods)
            or len(set(methods)) != len(methods)):
        raise ValueError(f"models must be all or a selection of {MODELS}")
    minimum = data.pop("min_history", 1)
    if getattr(args, "min_history", None) is not None:
        minimum = args.min_history
    minimums = positive(minimum if isinstance(minimum, list) else [minimum], "min_history")
    return name, methods, minimums


def catalogue_options(args, data, path):
    source = data.pop("summary", "qwen")
    backend = data.pop("embedding", "flant5xl")
    direct = data.pop("semantic_ids", None)
    if isinstance(direct, dict):
        unknown = direct.keys() - {"summary", "embedding"}
        if unknown:
            raise ValueError(f"Unknown semantic_ids settings: {unknown}")
        source, backend = direct.get("summary", source), direct.get("embedding", backend)
        direct = None
    cli_file = getattr(args, "semantic_ids", None)
    cli_source = getattr(args, "summary", None)
    cli_backend = getattr(args, "embedding", None)
    legacy = getattr(args, "ids", None)
    if cli_source or cli_backend or legacy:
        if cli_file:
            raise ValueError("Use --semantic-ids alone or select a summary and embedding")
        selected_source, selected_backend = selection(args)
        if cli_source or (legacy and legacy.startswith("metadata-")):
            source = selected_source
        if cli_backend or legacy:
            backend = selected_backend
        direct = None
    if source not in (*SOURCES, "metadata") or backend not in BACKENDS:
        raise ValueError(f"Unknown summary or embedding: {source}, {backend}")
    if args.command == "summarize" and source == "metadata":
        raise ValueError("Metadata does not use audio summaries")
    direct = cli_file or direct
    if direct is not None and args.command in ("summarize", "ids"):
        raise ValueError("semantic_ids selects an input file for recommendation. Use check to verify it.")
    custom = resolve_ids(direct, path.parent if path else ROOT) if direct is not None else None
    return source, backend, custom


def validate_model(method, options, experiment):
    if "beam_size" in options and options["beam_size"] < max(experiment["ks"]):
        raise ValueError(f"{method}.beam_size must be at least max(ks)")
    arch = options.get("architecture", {})
    if method == "tiger" and options["precision"] not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError("tiger.precision must be auto, fp32, bf16 or fp16")
    if method == "tiger" and arch["d_model"] % arch["nhead"]:
        raise ValueError("tiger.d_model must be divisible by nhead")
    if method == "sasrec" and arch["hidden_size"] % arch["heads"]:
        raise ValueError("sasrec.hidden_size must be divisible by heads")


def sweep_choices(spec):
    """Accept either explicitly paired TIGER options or a Cartesian product."""
    if isinstance(spec, list) and spec:
        for item in spec:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise ValueError("Each sweep entry needs a name")
            name = item["name"]
            if (not re.fullmatch(r"[\w-]+", name)
                    or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³]", name.upper())):
                raise ValueError(f"Invalid sweep name: {name}")
            yield name, {k: v for k, v in item.items() if k != "name"}
        return
    if not isinstance(spec, dict) or not spec:
        raise ValueError("sweep must be a non-empty grid or list of named settings")

    def grid(fields, prefix):
        axes = []
        for key, values in fields.items():
            if prefix == "sweep" and key == "architecture" and isinstance(values, dict) and values:
                values = list(grid(values, f"{prefix}.{key}"))
            if not isinstance(values, list) or not values:
                raise ValueError(f"{prefix}.{key} requires a non-empty list")
            axes.append(values)
        for values in product(*axes):
            yield dict(zip(fields, values))

    for overrides in grid(spec, "sweep"):
        yield None, overrides


def tiger_variants(spec, sections):
    experiment = sections["experiment"]
    base = {**{k: experiment[k] for k in SCHEDULE}, **sections["tiger"]}
    variants = {}
    names = set()
    for index, (name, overrides) in enumerate(sweep_choices(spec), 1):
        try:
            options = merge(base, overrides, "tiger")
            validate_model("tiger", options, experiment)
        except ValueError as exc:
            raise ValueError(f"sweep {name or index}: {exc}") from exc
        label = name or f"trial_{fingerprint(options)}"
        if label.casefold() in names:
            raise ValueError(f"Duplicate sweep name or grid combination: {label}")
        names.add(label.casefold())
        variants[label] = options
    return variants


def resolve_sections(defaults, data, methods):
    # Flat experiment and model keys may be mixed with per-model sections.
    changes = {s: {} for s in SECTIONS}
    sections = {s: data.pop(s) for s in SECTIONS if s in data}
    for key, value in data.items():
        if key in defaults["experiment"]:
            changes["experiment"][key] = value
        elif key in BACKENDS:
            changes["embeddings"][key] = value
        elif key in defaults["summarize"]:
            changes["summarize"][key] = value
        elif all(key in defaults[m] for m in methods):
            for method in methods:
                changes[method][key] = value
        else:
            raise ValueError(f"Unknown or model-specific setting {key}. Check the selected models.")
    resolved = {}
    for section, base in defaults.items():
        flat = merge(base, changes[section], section)
        overrides = sections.get(section, {})
        if section in MODELS and isinstance(overrides, dict):
            # Model-specific schedules are independent of the shared split and metrics.
            for key in SCHEDULE:
                if key in overrides:
                    flat[key] = resolved["experiment"][key]
        resolved[section] = merge(flat, overrides, section)

    experiment = resolved["experiment"]
    if timestamp(experiment["validation_start"]) >= timestamp(experiment["test_start"]):
        raise ValueError("validation_start must precede test_start")
    return resolved


def split_file(experiment, defaults):
    # Changing the input window alone does not change the shared archive.
    split = {k: experiment[k] for k in ("session_minutes", "validation_start", "test_start")}
    if any(v != defaults[k] for k, v in split.items()):
        return SPLIT.with_name(f"temporal-{fingerprint(split)}.npz")
    return SPLIT


def load_plan(args):
    path, data = read_config(args.config) if args.config else (None, {})
    defaults = {s: config("summary" if s == "summarize" else s) for s in SECTIONS}
    # Existing standalone summary.yaml and rq_kmeans.yaml are also valid inputs.
    if data.get("models") and isinstance(data["models"], dict) and set(data["models"]).issubset(SOURCES):
        data = {"summarize": data}
    if "levels" in data or "codebook_size" in data or "epochs_per_level" in data:
        data = {"rq_kmeans": data}

    name, methods, minimums = run_options(args, data, path)
    configured_colab = data.pop("colab", False)
    if not isinstance(configured_colab, bool):
        raise ValueError("colab requires true or false")
    colab = bool(getattr(args, "colab", False) or configured_colab)
    source, backend, custom = catalogue_options(args, data, path)
    sweeping = "sweep" in data
    if sweeping and methods != ["tiger"]:
        raise ValueError("sweep requires models: [tiger]")
    if sweeping and args.command in ("train", "predict"):
        raise ValueError("Use run, check or evaluate with a TIGER sweep")
    if not sweeping and getattr(args, "jobs", 1) != 1:
        raise ValueError("--jobs requires a TIGER sweep in the YAML file")
    spec = data.pop("sweep", None)
    resolved = resolve_sections(defaults, data, methods)
    experiment = resolved["experiment"]
    variants = {}
    if sweeping:
        variants = tiger_variants(spec, resolved)
    else:
        for method in methods:
            validate_model(method, resolved[method], experiment)

    split_path = split_file(experiment, defaults["experiment"])

    # Only regenerate the affected stage and its dependents.
    variant = {}

    def directory(base):
        return base / fingerprint(variant) if variant else base

    if source != "metadata":
        model = resolved["summarize"]["models"][source]
        if model != defaults["summarize"]["models"][source]:
            variant["summary"] = model
    summary_file = directory(SUMMARIES / source) / "summaries.jsonl"
    for key, value in resolved["embeddings"][backend].items():
        if key != "batch_size" and value != defaults["embeddings"][backend][key]:
            variant[key] = value
    embedding_dir = directory(EMBEDDINGS / source / backend)
    if resolved["rq_kmeans"] != defaults["rq_kmeans"]:
        variant["rq_kmeans"] = resolved["rq_kmeans"]
    id_file = custom or directory(IDS / source / backend) / "semantic_ids.jsonl"
    return Plan(name, methods, minimums, source, backend, resolved, custom, split_path,
                summary_file, embedding_dir, id_file, variants, colab)
