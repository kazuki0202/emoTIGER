"""Predict every eligible next track once and score by observed history length."""

import json
import math
from collections import Counter
from itertools import zip_longest

from .common import atomic, digest, records, save_json
from .tasks import Task
from .training import load_checkpoint


def query(split, pos):
    return {"user_id": str(split.users[split.user[pos]]), "position": int(pos),
            "target": str(split.tracks[split.item[pos] - 1]),
            "history_length": int(split.right[pos] - split.left[pos])}


def metrics(ranks, users, ks, covered, catalogue_size):
    n = sum(ranks.values())
    out = {"users": users, "queries": n}
    for k in ks:
        hits = sum(count for rank, count in ranks.items() if rank <= k)
        gain = sum(count / math.log2(rank + 1) for rank, count in ranks.items() if rank <= k)
        out[f"Recall@{k}"] = hits / n if n else None
        out[f"NDCG@{k}"] = gain / n if n else None
        out[f"CatalogCoverage@{k}"] = len(covered[k]) / catalogue_size if n and catalogue_size else None
    return out


def score_by_history(split, positions, predictions, ks, minimums):
    """Validate the whole file, including rows below the requested thresholds."""
    tracks = set(split.tracks.tolist())
    train_users = set(split.user[split.period == 0].tolist())
    groups = ("existing", "new")
    ranks = {m: {g: Counter() for g in groups} for m in minimums}
    users = {m: {g: set() for g in groups} for m in minimums}
    covered = {minimum: {group: {cutoff: set() for cutoff in ks} for group in groups}
               for minimum in minimums}
    size = min(max(ks), len(tracks))
    for pos, row in zip_longest(positions, predictions):
        if pos is None or row is None or any(row.get(k) != v for k, v in query(split, pos).items()):
            raise ValueError("Predictions do not match the test queries")
        candidates = row["recommendations"]
        if (len(candidates) != size or len(set(candidates)) != size
                or not tracks.issuperset(candidates)):
            raise ValueError("Incomplete ranking, duplicate or unknown track")
        rank = candidates.index(row["target"]) + 1 if row["target"] in candidates else math.inf
        user = int(split.user[pos])
        group = "existing" if user in train_users else "new"
        for minimum in minimums:
            if row["history_length"] >= minimum:
                ranks[minimum][group][rank] += 1
                users[minimum][group].add(user)
                for cutoff in ks:
                    covered[minimum][group][cutoff].update(candidates[:cutoff])

    results = {}
    for m in minimums:
        overall = ranks[m]["existing"] + ranks[m]["new"]
        overall_covered = {cutoff: covered[m]["existing"][cutoff] | covered[m]["new"][cutoff]
                           for cutoff in ks}
        results[m] = {
            **metrics(overall, sum(len(users[m][g]) for g in groups), ks, overall_covered, len(tracks)),
            "user_groups": {group: metrics(ranks[m][group], len(users[m][group]), ks,
                                           covered[m][group], len(tracks)) for group in groups},
        }
    return results


def score(split, positions, predictions, ks):
    return score_by_history(split, positions, predictions, ks, [1])[1]


def test_model(folder, identity, method, cfg, split, catalog, device, minimum, predict_only=False,
               *, colab=False):
    def rank(positions):
        state = load_checkpoint(folder / "best.pt", identity)
        task = Task(method, cfg, split, catalog, device, state.get("p5_config"), colab=colab)
        task.model.load_state_dict(state["model"])
        return task.rank(positions)

    return evaluate_predictions(folder, identity, cfg, split, rank, minimum, predict_only)


def evaluate_predictions(folder, identity, cfg, split, rank, minimum, predict_only=False):
    """Load a model via rank(positions) only on a prediction cache miss."""
    minimums = [minimum] if isinstance(minimum, int) else minimum
    positions = split.targets("test")
    if not len(positions) or min(minimums) < 1:
        raise ValueError("Test predictions require at least one earlier song in the same session")
    if not predict_only and (split.right[positions] - split.left[positions]).max() < max(minimums):
        raise ValueError("No eligible test queries for the requested minimum history")
    best = folder / "best.pt"
    predictions = folder / "predictions.jsonl"
    manifest = folder / "predictions.json"
    cached = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    settings = {"identity": identity, "checkpoint_sha256": digest(best), "min_history": 1,
                "top_k": max(cfg["ks"]), "beam_size": cfg.get("beam_size")}
    if (not predictions.exists() or cached.get("settings") != settings
            or cached.get("sha256") != digest(predictions)):
        with atomic(predictions) as stream:
            for pos, ranking in zip(positions, rank(positions), strict=True):
                stream.write(json.dumps({**query(split, pos), "recommendations": ranking}) + "\n")
        save_json(manifest, {"settings": settings, "sha256": digest(predictions)})
    if predict_only:
        return {"queries": len(positions), "file": str(predictions)}

    results = score_by_history(split, positions, records(predictions), cfg["ks"], minimums)
    for m, result in results.items():
        result.update(min_history=m, checkpoint_sha256=settings["checkpoint_sha256"])
        save_json(folder / f"min{m}" / "evaluation.json", result)
    return results[minimum] if isinstance(minimum, int) else results
