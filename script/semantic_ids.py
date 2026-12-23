"""Residual MiniBatchKMeans, followed by a deterministic collision ordinal."""

import json
from collections import Counter

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from .common import atomic, digest, save_json
from .embeddings import batches, contexts, ensure_embeddings, load_embeddings
from .history import catalogue


def nearest(x, centers):
    distances = ((x * x).sum(axis=1, keepdims=True)
                 + (centers * centers).sum(axis=1)[None, :] - 2.0 * x @ centers.T)
    return np.argmin(distances, axis=1)


def quantize(vectors, settings, codebooks=None):
    size = settings["codebook_size"]
    batch_size = settings["batch_size"]
    if (not 1 <= size <= min(len(vectors), batch_size)
            or min(settings["levels"], settings["epochs_per_level"]) < 1):
        raise ValueError("Invalid number of clusters or levels")
    residual = vectors.copy()
    levels, codes = [], []
    for level in range(settings["levels"]):
        if codebooks is None:
            model = MiniBatchKMeans(n_clusters=size, batch_size=batch_size, n_init="auto",
                                    random_state=settings["seed"] + level)
            for _ in range(settings["epochs_per_level"]):
                for batch in batches(residual, batch_size):
                    model.partial_fit(batch)
            centers = model.cluster_centers_
        else:
            centers = codebooks[level]
        level_codes = np.concatenate([nearest(batch, centers) for batch in batches(residual, batch_size)])
        levels.append(centers)
        codes.append(level_codes)
        for batch, indices in zip(batches(residual, batch_size), batches(level_codes, batch_size)):
            batch -= centers[indices]
    return levels, np.stack(codes, axis=1)


def assign(tracks, codes):
    counts = Counter()
    for i in sorted(range(len(tracks)), key=tracks.__getitem__):
        raw = tuple(codes[i].tolist())
        yield {"track_id": tracks[i], "codes": [*raw, counts[raw]]}
        counts[raw] += 1


def build_ids(plan):
    folder = plan.id_file.parent
    directory = plan.embedding_dir
    texts = contexts(catalogue(), plan.source, plan.summary_file)
    ensure_embeddings(directory, plan.backend, texts, plan.sections["embeddings"])
    tracks, values, signature = load_embeddings(directory)
    settings = plan.sections["rq_kmeans"]
    path = folder / "rq_kmeans.npz"
    metadata = path.with_suffix(".metadata.json")
    output = plan.id_file
    levels = None
    if metadata.exists():
        info = json.loads(metadata.read_text(encoding="utf-8"))
        if (info.get("embeddings_sha256") != signature
                or (path.exists() and digest(path) != info["checkpoint_sha256"])
                or any(info.get(k) != v for k, v in settings.items())):
            raise ValueError(f"Existing codebook differs from settings or inputs in {folder}")
        if output.exists() and digest(output) == info.get("semantic_ids_sha256"):
            return {"items": len(tracks), "reused": str(output)}
        if not path.exists():
            raise ValueError(f"Missing original codebook and verified Semantic IDs in {folder}")
        with np.load(path, allow_pickle=False) as archive:
            levels = [archive[f"level_{i}"] for i in range(settings["levels"])]
    elif path.exists() or output.exists():
        raise ValueError(f"Cannot verify existing Semantic IDs without {metadata}")
    with threadpool_limits(limits=4):
        levels, codes = quantize(values, settings, levels)
    if not path.exists():
        with atomic(path, binary=True) as stream:
            np.savez_compressed(stream, **{f"level_{i}": v for i, v in enumerate(levels)})
    info = {**settings, "training_items": len(tracks), "dimension": values.shape[1],
            "checkpoint_sha256": digest(path), "embeddings_sha256": signature}
    save_json(metadata, info)
    with atomic(output) as stream:
        for row in assign(tracks, codes):
            stream.write(json.dumps(row) + "\n")
    save_json(metadata, {**info, "semantic_ids_sha256": digest(output)})
    counts = Counter(map(tuple, codes))
    report = {"items": len(tracks), "unique_raw_semantic_ids": len(counts),
              "max_collision_group_size": max(counts.values()), "deduplicated": True}
    save_json(output.with_suffix(".metrics.json"), report)
    return {**report, "file": str(output)}
