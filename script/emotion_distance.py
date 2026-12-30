"""Exact shared-code distances and track-level permutation tests."""

import numpy as np


def _grouping(keys):
    _, inverse, sizes = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    pairs = int(np.sum(sizes * (sizes - 1) // 2))
    return inverse, sizes, pairs


def _squared_sum(matrix, norms, inverse, sizes):
    sums = np.column_stack([
        np.bincount(inverse, weights=matrix[:, dimension], minlength=len(sizes))
        for dimension in range(matrix.shape[1])
    ])
    return max(float(np.sum(sizes[inverse] * norms) - np.sum(sums * sums)), 0.0)


def evaluate_code_sharing(codes, matrix, permutations=999, seed=42):
    if permutations < 0:
        raise ValueError("permutations must be non-negative")
    count, levels = codes.shape
    total_pairs = count * (count - 1) // 2
    std = matrix.std(axis=0)
    standardized = (matrix - matrix.mean(axis=0)) / np.where(std == 0, 1.0, std)
    spaces = {"raw": matrix, "z": standardized}
    norms = {name: np.sum(values * values, axis=1) for name, values in spaces.items()}
    total_squared = {
        name: max(float(count * norms[name].sum() - np.sum(values.sum(axis=0) ** 2)), 0.0)
        for name, values in spaces.items()
    }
    rows = []
    groups = []
    observed = []
    for kind in ("prefix", "level"):
        for level in range(1, levels + 1):
            keys = codes[:, :level] if kind == "prefix" else codes[:, level - 1:level]
            inverse, sizes, shared_pairs = _grouping(keys)
            different_pairs = total_pairs - shared_pairs
            row = {"kind": kind, "level": level, "clusters": len(sizes),
                   "shared_pairs": shared_pairs, "different_pairs": different_pairs,
                   "permutations": permutations, "p_value": None, "p_value_holm": None}
            shared_squared = {}
            for name, values in spaces.items():
                shared_squared[name] = _squared_sum(values, norms[name], inverse, sizes)
                shared_rms = np.sqrt(shared_squared[name] / shared_pairs) if shared_pairs else None
                different_rms = (
                    np.sqrt(max(total_squared[name] - shared_squared[name], 0.0) / different_pairs)
                    if different_pairs else None
                )
                row[f"shared_rms_l2_{name}"] = None if shared_rms is None else float(shared_rms)
                row[f"different_rms_l2_{name}"] = None if different_rms is None else float(different_rms)
                row[f"reduction_pct_{name}"] = (
                    float(100.0 * (1.0 - shared_rms / different_rms))
                    if shared_rms is not None and different_rms else None
                )
            rows.append(row)
            groups.append((inverse, sizes))
            observed.append(shared_squared["z"])

    rng = np.random.default_rng(seed)
    hits = np.zeros(len(rows), dtype=np.int64)
    for _ in range(permutations):
        order = rng.permutation(count)
        shuffled = standardized[order]
        shuffled_norms = norms["z"][order]
        for index, (inverse, sizes) in enumerate(groups):
            if rows[index]["shared_pairs"] and rows[index]["different_pairs"]:
                value = _squared_sum(shuffled, shuffled_norms, inverse, sizes)
                tolerance = 1e-10 * max(1.0, abs(observed[index]))
                hits[index] += value <= observed[index] + tolerance
    for index, row in enumerate(rows):
        if permutations and row["shared_pairs"] and row["different_pairs"]:
            row["p_value"] = float((hits[index] + 1) / (permutations + 1))
    return rows


def adjust_sharing_pvalues(results):
    rows = [row for report in results.values() for row in report.get("code_sharing", [])
            if row["p_value"] is not None]
    previous = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda row: row["p_value"])):
        previous = min(1.0, max(previous, row["p_value"] * (len(rows) - rank)))
        row["p_value_holm"] = previous
