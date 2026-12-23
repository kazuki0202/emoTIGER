"""Reuse verified Music4All shards or encode missing texts in batches."""

import hashlib
import json
from contextlib import closing

import numpy as np

from .common import RAW, atomic, config, digest, records, save_json
from .metadata import descriptions
from .openai_embeddings import OpenAITextEmbedder, openai_batches


class FlanEncoder:
    def __init__(self, model_id, max_input_tokens, load_in_4bit):
        import torch
        from transformers import AutoTokenizer, T5EncoderModel

        self.limit = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        options = {}
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            options.update(dtype=dtype, device_map=0)
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                options["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
                )
        self.model = T5EncoderModel.from_pretrained(model_id, **options).eval()
        self.dimension = self.model.config.d_model

    def encode(self, texts):
        import torch

        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=self.limit,
                                pad_to_multiple_of=8, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            return torch.nn.functional.normalize(pooled, dim=1).float().cpu().numpy()

    def close(self):
        self.model = self.tokenizer = None


def contexts(tracks, summary, summary_file):
    source = (descriptions(RAW, tracks) if summary == "metadata"
              else records(summary_file))
    result = {}
    for row in source:
        track, text = row["track_id"], row["context_text"]
        if track in result or not text.strip():
            raise ValueError(f"Duplicate or empty context for {track}")
        result[track] = {"track_id": track, "context_text": text,
                         "context_sha256": hashlib.sha256(text.encode()).hexdigest()}
    if result.keys() != set(tracks):
        raise ValueError("Contexts and Music4All tracks differ")
    return result


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def ensure_embeddings(directory, backend, texts, settings=None):
    options = (settings or config("embeddings"))[backend].copy()
    size = options.pop("batch_size")
    metadata = directory / "metadata.json"
    index = directory / "index.jsonl"
    old = list(records(index)) if index.exists() else []
    expected = {"model_id": options["model_id"], "max_input_tokens": options["max_input_tokens"],
                "normalized": True}
    if old:
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if any(saved[k] != v for k, v in expected.items()):
            raise ValueError(f"Embedding settings differ from {metadata}")
    if size < 1:
        raise ValueError("Embedding batch size must be positive")
    seen = set()
    for row in old:
        track = row["track_id"]
        if (track in seen or track not in texts
                or row["context_sha256"] != texts[track]["context_sha256"]):
            raise ValueError(f"Embedding index differs from inputs for {track}")
        seen.add(track)
    missing = [row for track, row in texts.items() if track not in seen]
    if not missing:
        return
    encoder_type = FlanEncoder if backend == "flant5xl" else OpenAITextEmbedder
    with closing(encoder_type(**options)) as encoder:
        if old and encoder.dimension != saved["dimension"]:
            raise ValueError("Embedding dimension changed")
        save_json(metadata, {**expected, "dimension": encoder.dimension, "backend": backend})
        shard = max((row["shard"] for row in old), default=-1) + 1
        for group in batches(missing, 512):
            requests = (openai_batches(group, size, options["max_input_tokens"])
                        if backend == "openai" else batches(group, size))
            matrix = np.concatenate([encoder.encode([r["context_text"] for r in batch])
                                     for batch in requests])
            if matrix.shape != (len(group), encoder.dimension) or not np.isfinite(matrix).all():
                raise ValueError("Invalid embedding matrix")
            filename = f"part-{shard:05d}.npy"
            with atomic(directory / filename, binary=True) as stream:
                np.save(stream, matrix, allow_pickle=False)
            for i, row in enumerate(group):
                old.append({"track_id": row["track_id"], "file": filename,
                            "context_sha256": row["context_sha256"], "shard": shard, "row": i})
            # Commit complete shards only, so a restart never sees a partial JSON line.
            with atomic(index) as stream:
                for entry in old:
                    stream.write(json.dumps(entry) + "\n")
            shard += 1


def load_embeddings(directory):
    index = directory / "index.jsonl"
    dimension = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))["dimension"]
    entries = list(records(index))
    tracks = []
    values = np.empty((len(entries), dimension), dtype=np.float32)
    current = None
    checksum = hashlib.sha256(digest(index).encode())
    for i, row in enumerate(entries):
        name = f"part-{int(row['shard']):05d}.npy"
        if row["file"] != name:
            raise ValueError("Unexpected embedding filename")
        if name != current:
            matrix = np.load(directory / name, allow_pickle=False)
            if matrix.ndim != 2 or matrix.shape[1] != dimension or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid embeddings in {name}")
            checksum.update(matrix.tobytes())
            current = name
        if not 0 <= row["row"] < len(matrix):
            raise ValueError(f"Invalid row in {name}")
        tracks.append(row["track_id"])
        values[i] = matrix[row["row"]]
    return tracks, values, checksum.hexdigest()
