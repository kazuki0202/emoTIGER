"""Project paths and file formats shared by the commands."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "music4all"
SPLIT = DATA / "sequences" / "temporal.npz"
OUTPUT = ROOT / "output"
SUMMARIES = OUTPUT / "summaries"
EMBEDDINGS = OUTPUT / "embeddings"
IDS = OUTPUT / "semantic_ids"
RECOMMENDATIONS = OUTPUT / "recommendations"
PROMPTS = ROOT / "config" / "prompt"


def load_environment(path=None):
    from dotenv import load_dotenv

    return load_dotenv(dotenv_path=ROOT / ".env" if path is None else path,
                       override=False, encoding="utf-8-sig")


def config(name):
    path = ROOT / "config" / "model" / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


@contextmanager
def atomic(path, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": "\n"}
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, **mode)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, data):
    with atomic(path) as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
