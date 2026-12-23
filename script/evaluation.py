"""Test the first eligible next track per user against the full catalogue."""

import json
import math
from itertools import zip_longest

from .common import atomic, digest, records, save_json
from .tasks import Task
from .training import load_checkpoint


def query(split, pos):
    return {"user_id": str(split.users[split.user[pos]]), "position": int(pos),
            "target": str(split.tracks[split.item[pos] - 1]),
            "history_length": int(split.right[pos] - split.left[pos])}


def score(split, positions, predictions, ks):
    tracks = set(split.tracks.tolist())
    train_users = set(split.user[split.period == 0].tolist())
    ranks = {"overall": [], "existing": [], "new": []}
    for pos, row in zip_longest(positions, predictions):
        if pos is None or row is None or any(row.get(k) != v for k, v in query(split, pos).items()):
            raise ValueError("Predictions do not match the test queries")
        candidates = row["recommendations"]
        if (len(candidates) != min(max(ks), len(tracks)) or len(set(candidates)) != len(candidates)
                or not tracks.issuperset(candidates)):
            raise ValueError("Incomplete ranking, duplicate or unknown track")
        rank = candidates.index(row["target"]) + 1 if row["target"] in candidates else math.inf
        ranks["overall"].append(rank)
        ranks["existing" if split.user[pos] in train_users else "new"].append(rank)

    def metrics(values):
        n = len(values)
        out = {"users": n, "queries": n}
        for k in ks:
            hits = [v for v in values if v <= k]
            out[f"Recall@{k}"] = len(hits) / n if n else None
            out[f"NDCG@{k}"] = sum(1 / math.log2(v + 1) for v in hits) / n if n else None
        return out

    return {**metrics(ranks["overall"]),
            "user_groups": {g: metrics(ranks[g]) for g in ("existing", "new")}}


def test_model(folder, identity, method, cfg, split, catalog, device, minimum, predict_only=False):
    positions = split.targets("test", minimum)
    if not len(positions):
        raise ValueError(f"No test users with {minimum} earlier songs in the same session")
    best = folder / "best.pt"
    target = folder / f"min{minimum}"
    predictions = target / "predictions.jsonl"
    manifest = target / "predictions.json"
    settings = {"identity": identity, "checkpoint_sha256": digest(best), "min_history": minimum,
                "top_k": max(cfg["ks"]), "beam_size": cfg.get("beam_size")}
    cached = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if (predict_only or not predictions.exists() or cached.get("settings") != settings
            or cached.get("sha256") != digest(predictions)):
        state = load_checkpoint(best, identity)
        task = Task(method, cfg, split, catalog, device, state.get("p5_config"))
        task.model.load_state_dict(state["model"])
        with atomic(predictions) as stream:
            for pos, ranking in zip(positions, task.rank(positions), strict=True):
                stream.write(json.dumps({**query(split, pos), "recommendations": ranking}) + "\n")
        save_json(manifest, {"settings": settings, "sha256": digest(predictions)})
    if predict_only:
        return {"queries": len(positions), "file": str(predictions)}
    result = {**score(split, positions, records(predictions), cfg["ks"]),
              "min_history": minimum, "checkpoint_sha256": settings["checkpoint_sha256"]}
    save_json(target / "evaluation.json", result)
    return result
