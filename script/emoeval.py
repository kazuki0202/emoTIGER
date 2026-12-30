"""Evaluate whether deeper Semantic ID prefix sharing corresponds to closer GEMS emotion vectors."""

import csv
import json
from pathlib import Path

import numpy as np

from .common import DATA, IDS, RAW, atomic, config, digest, records, save_json
from .emotion_distance import evaluate_code_sharing

DEFAULT_GEMS = DATA / "emoeval" / "id_gems.tsv"
VALENCE_ENERGY_COLS = ("valence", "energy")
SPOTIFY_NUMERIC = ("danceability", "energy", "valence", "tempo", "mode",
                   "popularity", "duration_ms", "release")


def read_gems_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"Empty GEMS file: {path}") from None
        if len(header) < 2 or header[0] != "id":
            raise ValueError(f"Expected 'id' followed by dimension columns in {path}")
        dims = header[1:]
        tracks = []
        rows = []
        seen = set()
        width = len(dims)
        for line_no, parts in enumerate(reader, 2):
            if not parts:
                continue
            if len(parts) != width + 1:
                raise ValueError(f"Expected {width + 1} columns at {path}:{line_no}")
            track_id = parts[0].strip()
            if not track_id or track_id in seen:
                raise ValueError(f"Duplicate or empty track id '{track_id}' at {path}:{line_no}")
            seen.add(track_id)
            tracks.append(track_id)
            rows.append([float(v) for v in parts[1:]])
    if not tracks:
        raise ValueError(f"No GEMS vectors found in {path}")
    matrix = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite GEMS values in {path}")
    return tracks, dims, matrix


def _read_catalogue_ids(raw_dir):
    info_path = raw_dir / "id_information.csv"
    if not info_path.is_file():
        return None
    with info_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        return [row["id"] for row in reader]


def _read_spotify_features(raw_dir, target_ids):
    meta_path = raw_dir / "id_metadata.csv"
    if not meta_path.is_file():
        return None
    table = {}
    with meta_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        cols = [c for c in SPOTIFY_NUMERIC if c in (reader.fieldnames or ())]
        if len(cols) < 4:
            return None
        for row in reader:
            table[row["id"]] = [float(row[c]) for c in cols]
    if any(t not in table for t in target_ids):
        return None
    x = np.asarray([table[t] for t in target_ids], dtype=np.float64)
    mean = x.mean(axis=0)
    std = np.where(x.std(axis=0) == 0, 1.0, x.std(axis=0))
    z = (x - mean) / std
    return np.hstack([np.ones((len(z), 1)), z, z * z])


def _first_sorted_block(tracks):
    for i in range(1, len(tracks)):
        if tracks[i] < tracks[i - 1]:
            return i
    return len(tracks)


def _estimate_two_missing_changepoints(x_rem, vals_rest, x_seed, vals_seed):
    """Locate two omitted rows in Music4All-Onion id_gems.tsv using Spotify features alone."""
    n_rest = len(vals_rest)
    # Initial ridge regression from the unshifted first block (509 tracks).
    reg_eye = 10.0 * np.eye(x_seed.shape[1])
    reg_eye[0, 0] = 0.0
    weights = np.linalg.solve(x_seed.T @ x_seed + reg_eye, x_seed.T @ vals_seed)
    y_hat = x_rem @ weights

    def best_two_splits(pred):
        e0 = np.sum((vals_rest - pred[:-2]) ** 2, axis=1)
        e1 = np.sum((vals_rest - pred[1:-1]) ** 2, axis=1)
        e2 = np.sum((vals_rest - pred[2:]) ** 2, axis=1)
        # Minimize sum_{i < k1} e0[i] + sum_{k1 <= i < k2} e1[i] + sum_{i >= k2} e2[i]
        # = sum(e2) + pref(e0 - e1)[k1] + pref(e1 - e2)[k2] with 0 <= k1 <= k2 <= n_rest.
        d01 = np.concatenate([[0.0], np.cumsum(e0 - e1)])
        d12 = np.concatenate([[0.0], np.cumsum(e1 - e2)])
        best_k1_up_to = np.zeros(n_rest + 1, dtype=np.int64)
        min_d01 = np.empty(n_rest + 1, dtype=np.float64)
        cur_idx = 0
        cur_val = d01[0]
        for idx in range(n_rest + 1):
            if d01[idx] < cur_val:
                cur_val = d01[idx]
                cur_idx = idx
            best_k1_up_to[idx] = cur_idx
            min_d01[idx] = cur_val
        k2 = int(np.argmin(min_d01 + d12))
        k1 = int(best_k1_up_to[k2])
        return k1, k2

    k1, k2 = best_two_splits(y_hat)
    # Refine once on interior segments far from k1 and k2 when large enough.
    margin = 200
    idx_x, idx_y = [], []
    if k1 > margin * 2:
        idx_x.append(x_rem[margin:k1 - margin])
        idx_y.append(vals_rest[margin:k1 - margin])
    if k2 - k1 > margin * 2:
        idx_x.append(x_rem[k1 + margin + 1:k2 - margin + 1])
        idx_y.append(vals_rest[k1 + margin:k2 - margin])
    if n_rest - k2 > margin * 2:
        idx_x.append(x_rem[k2 + margin + 2:n_rest - margin + 2])
        idx_y.append(vals_rest[k2 + margin:n_rest - margin])
    if idx_x:
        x_tr = np.vstack([x_seed, *idx_x])
        y_tr = np.vstack([vals_seed, *idx_y])
        weights = np.linalg.solve(x_tr.T @ x_tr + reg_eye, x_tr.T @ y_tr)
        k1, k2 = best_two_splits(x_rem @ weights)
    return k1, k2


def load_gems(path=DEFAULT_GEMS, mode="aligned", boundary_margin=15, raw_dir=RAW):
    """Load GEMS vectors with explicit handling of Music4All-Onion's 2-row ID truncation bug."""
    if mode not in ("aligned", "first509", "raw"):
        raise ValueError(f"Unknown GEMS mode: {mode}")
    if boundary_margin < 0:
        raise ValueError("boundary_margin must be non-negative")
    tracks, dims, matrix = read_gems_tsv(path)
    split_idx = _first_sorted_block(tracks)
    info = {
        "file": str(path),
        "sha256": digest(path),
        "mode": mode,
        "raw_rows": len(tracks),
        "dimensions": dims,
        "first_sorted_block_rows": split_idx,
        "shift_detected": False,
        "alignment_applied": False,
    }
    if mode == "first509":
        retained = split_idx
        info["retained_rows"] = retained
        return tracks[:retained], dims, matrix[:retained], info

    cat_ids = _read_catalogue_ids(raw_dir)
    if cat_ids is not None and split_idx < len(tracks):
        seed_set = set(tracks[:split_idx])
        rem_ids = [t for t in cat_ids if t not in seed_set]
        missing_count = len(rem_ids) - (len(tracks) - split_idx)
        if missing_count == 2 and tracks[split_idx:] == rem_ids[:-2]:
            info["shift_detected"] = True
            info["truncated_tail_ids"] = rem_ids[-2:]
            if mode == "aligned":
                all_ids = tracks[:split_idx] + rem_ids
                feats = _read_spotify_features(raw_dir, all_ids)
                if feats is None:
                    raise ValueError(
                        "Detected 2-row shift in id_gems.tsv, but id_metadata.csv is unavailable "
                        "for alignment; use --mode first509 or --mode raw"
                    )
                x_seed = feats[:split_idx]
                x_rem = feats[split_idx:]
                vals_seed = matrix[:split_idx]
                vals_rest = matrix[split_idx:]
                k1, k2 = _estimate_two_missing_changepoints(x_rem, vals_rest, x_seed, vals_seed)
                aligned_rest_ids = rem_ids[:k1] + rem_ids[k1 + 1:k2 + 1] + rem_ids[k2 + 2:]
                keep_mask = np.ones(len(vals_rest), dtype=bool)
                if boundary_margin > 0:
                    keep_mask[max(0, k1 - boundary_margin):min(len(vals_rest), k1 + boundary_margin)] = False
                    keep_mask[max(0, k2 - boundary_margin):min(len(vals_rest), k2 + boundary_margin)] = False
                kept_rest_ids = [tid for tid, keep in zip(aligned_rest_ids, keep_mask) if keep]
                out_tracks = tracks[:split_idx] + kept_rest_ids
                out_matrix = np.vstack([vals_seed, vals_rest[keep_mask]])
                info.update({
                    "alignment_applied": True,
                    "boundary_margin": boundary_margin,
                    "estimated_omitted_positions_in_rest": [k1, k2 + 1],
                    "estimated_omitted_track_ids": [rem_ids[k1], rem_ids[k2 + 1]],
                    "excluded_boundary_rows": int((~keep_mask).sum()),
                    "retained_rows": len(out_tracks),
                })
                return out_tracks, dims, out_matrix, info

    info["retained_rows"] = len(tracks)
    return tracks, dims, matrix, info


def load_valence_energy(raw_dir=RAW, columns=VALENCE_ENERGY_COLS):
    """Load official Music4All Spotify valence and energy vectors (all 109,269 tracks, no missing rows)."""
    meta_path = raw_dir / "id_metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    tracks = []
    rows = []
    seen = set()
    with meta_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        missing_cols = [c for c in columns if c not in (reader.fieldnames or ())]
        if missing_cols:
            raise ValueError(f"Missing columns {missing_cols} in {meta_path}")
        for line_no, row in enumerate(reader, 2):
            tid = (row.get("id") or "").strip()
            if not tid or tid in seen:
                raise ValueError(f"Duplicate or empty track id '{tid}' at {meta_path}:{line_no}")
            seen.add(tid)
            tracks.append(tid)
            rows.append([float(row[c]) for c in columns])
    if not tracks:
        raise ValueError(f"No rows found in {meta_path}")
    matrix = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite values in {meta_path} for columns {columns}")
    info = {
        "target": "valence-energy",
        "file": str(meta_path),
        "sha256": digest(meta_path),
        "mode": "official",
        "raw_rows": len(tracks),
        "retained_rows": len(tracks),
        "dimensions": list(columns),
        "shift_detected": False,
        "alignment_applied": False,
    }
    return tracks, list(columns), matrix, info


def infer_hierarchy_levels(id_file, code_width, requested_levels=None):
    if requested_levels is not None:
        if not 1 <= requested_levels <= code_width:
            raise ValueError(f"levels must be between 1 and {code_width}")
        return requested_levels
    meta_path = id_file.parent / "rq_kmeans.metadata.json"
    if meta_path.is_file():
        levels = json.loads(meta_path.read_text(encoding="utf-8")).get("levels")
        if isinstance(levels, int) and 1 <= levels <= code_width:
            return levels
    metrics_path = id_file.with_suffix(".metrics.json")
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("deduplicated") and code_width > 1:
            return code_width - 1
    default_levels = config("rq_kmeans")["levels"]
    if code_width == default_levels + 1:
        return default_levels
    return code_width


def load_semantic_codes(id_file, requested_levels=None):
    rows = list(records(id_file))
    if not rows:
        raise ValueError(f"Empty Semantic ID file: {id_file}")
    width = len(rows[0]["codes"])
    if width < 1:
        raise ValueError(f"Invalid empty codes in {id_file}")
    tracks = []
    codes = np.empty((len(rows), width), dtype=np.int64)
    seen = set()
    for i, row in enumerate(rows):
        tid = row["track_id"]
        seq = row["codes"]
        if tid in seen or len(seq) != width or any(type(v) is not int or v < 0 for v in seq):
            raise ValueError(f"Invalid or duplicate Semantic ID entry for {tid} in {id_file}")
        seen.add(tid)
        tracks.append(tid)
        codes[i] = seq
    levels = infer_hierarchy_levels(id_file, width, requested_levels)
    return tracks, codes[:, :levels], width, levels


def _group_slices(keys):
    """Partition row indices by identical key tuples."""
    n = len(keys)
    if keys.shape[1] == 0:
        return np.arange(n, dtype=np.int64), np.array([0, n], dtype=np.int64), np.zeros(n, dtype=np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    sorted_inv = inverse[order]
    boundaries = np.concatenate([[0], np.flatnonzero(np.diff(sorted_inv)) + 1, [n]])
    return order, boundaries, inverse


def _sample_depth_l2(x, prefix_codes, depth, exact_pair_count, max_pairs, rng):
    """Compute exact or stratified-sampled unsquared Euclidean distances for a given shared depth."""
    n = len(x)
    levels = prefix_codes.shape[1]
    if exact_pair_count == 0:
        return None
    order, bounds, _ = _group_slices(prefix_codes[:, :depth])
    sizes = np.diff(bounds)
    if depth == levels:
        pair_weights = sizes * (sizes - 1) // 2
    else:
        # Count exact depth pairs per depth-group by subtracting (depth+1) pairs.
        pair_weights = np.zeros(len(sizes), dtype=np.int64)
        next_codes = prefix_codes[:, depth]
        for g_idx, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            if end - start < 2:
                continue
            members = order[start:end]
            _, counts = np.unique(next_codes[members], return_counts=True)
            total_p = (end - start) * (end - start - 1) // 2
            sub_p = int(np.sum(counts * (counts - 1) // 2))
            pair_weights[g_idx] = total_p - sub_p

    valid_groups = np.flatnonzero(pair_weights > 0)
    if len(valid_groups) == 0:
        return None

    # Enumerate all pairs exactly when exact_pair_count <= max_pairs.
    if exact_pair_count <= max_pairs:
        idx_a = []
        idx_b = []
        for g_idx in valid_groups:
            members = order[bounds[g_idx]:bounds[g_idx + 1]]
            ii, jj = np.triu_indices(len(members), k=1)
            if depth < levels:
                keep = prefix_codes[members[ii], depth] != prefix_codes[members[jj], depth]
                ii, jj = ii[keep], jj[keep]
            idx_a.append(members[ii])
            idx_b.append(members[jj])
        a = np.concatenate(idx_a)
        b = np.concatenate(idx_b)
        sampled = False
    else:
        probs = pair_weights[valid_groups] / pair_weights[valid_groups].sum()
        a_chunks, b_chunks = [], []
        needed = max_pairs
        while needed > 0:
            batch = int(min(max(needed * 2, 4096), 200000))
            chosen = rng.choice(valid_groups, size=batch, replace=True, p=probs)
            starts = bounds[chosen]
            gsizes = sizes[chosen]
            u = rng.integers(0, gsizes)
            v = rng.integers(0, gsizes - 1)
            v = np.where(v >= u, v + 1, v)
            ia = order[starts + u]
            ib = order[starts + v]
            if depth < levels:
                ok = prefix_codes[ia, depth] != prefix_codes[ib, depth]
                ia, ib = ia[ok], ib[ok]
            if len(ia):
                take = min(needed, len(ia))
                a_chunks.append(ia[:take])
                b_chunks.append(ib[:take])
                needed -= take
        a = np.concatenate(a_chunks)
        b = np.concatenate(b_chunks)
        sampled = True

    dists = np.linalg.norm(x[a] - x[b], axis=1)
    q25, q50, q75 = np.percentile(dists, [25.0, 50.0, 75.0])
    return {
        "evaluated_pairs": int(len(dists)),
        "exact": not sampled,
        "mean_l2": float(dists.mean()),
        "std_l2": float(dists.std(ddof=0)),
        "median_l2": float(q50),
        "p25_l2": float(q25),
        "p75_l2": float(q75),
        "iqr_l2": float(q75 - q25),
    }


def evaluate_catalogue(id_file, gems_tracks, gems_dims, gems_matrix,
                       requested_levels=None, sample_pairs=100000, seed=42, permutations=None):
    id_tracks, raw_codes, code_width, levels = load_semantic_codes(id_file, requested_levels)
    code_map = dict(zip(id_tracks, range(len(id_tracks))))
    keep_gems = [i for i, tid in enumerate(gems_tracks) if tid in code_map]
    if len(keep_gems) < 2:
        raise ValueError(f"Insufficient overlapping tracks between GEMS and {id_file}")
    keep_ids = [code_map[gems_tracks[i]] for i in keep_gems]

    x_raw = gems_matrix[keep_gems]
    codes = raw_codes[keep_ids]
    n, d_gems = x_raw.shape

    std_raw = x_raw.std(axis=0, ddof=0)
    x_z = (x_raw - x_raw.mean(axis=0)) / np.where(std_raw == 0, 1.0, std_raw)
    norms = np.linalg.norm(x_raw, axis=1, keepdims=True)
    x_cos = x_raw / np.where(norms == 0, 1.0, norms)
    norms_z = np.linalg.norm(x_z, axis=1, keepdims=True)
    x_cos_z = x_z / np.where(norms_z == 0, 1.0, norms_z)

    norm2_raw = np.sum(x_raw * x_raw, axis=1)
    norm2_z = np.sum(x_z * x_z, axis=1)

    # Sufficient statistics for cumulative depths k = 0..levels.
    cum_stats = []
    # Also compute exact per-track neighbor sums at each cumulative depth k = 0..levels.
    track_cum_count = np.zeros((levels + 1, n), dtype=np.int64)
    track_cum_sq_raw = np.zeros((levels + 1, n), dtype=np.float64)

    for k in range(levels + 1):
        order, bounds, inv = _group_slices(codes[:, :k])
        n_groups = len(bounds) - 1
        sizes = np.diff(bounds)

        # Group sums via reduceat on sorted indices.
        starts = bounds[:-1]
        g_sum_raw = np.add.reduceat(x_raw[order], starts, axis=0)
        g_sum_z = np.add.reduceat(x_z[order], starts, axis=0)
        g_sum_cos = np.add.reduceat(x_cos[order], starts, axis=0)
        g_sum_cos_z = np.add.reduceat(x_cos_z[order], starts, axis=0)
        g_norm2_raw = np.add.reduceat(norm2_raw[order], starts)
        g_norm2_z = np.add.reduceat(norm2_z[order], starts)
        g_dim_norm2_raw = np.add.reduceat((x_raw * x_raw)[order], starts, axis=0)

        pairs_per_group = sizes * (sizes - 1) // 2
        total_pairs = int(pairs_per_group.sum())
        sq_raw = float(np.sum(sizes * g_norm2_raw - np.sum(g_sum_raw * g_sum_raw, axis=1)))
        sq_z = float(np.sum(sizes * g_norm2_z - np.sum(g_sum_z * g_sum_z, axis=1)))
        cos_sum = float(0.5 * np.sum(np.sum(g_sum_cos * g_sum_cos, axis=1) - sizes))
        cos_z_sum = float(0.5 * np.sum(np.sum(g_sum_cos_z * g_sum_cos_z, axis=1) - sizes))

        ssw_dim_raw = np.sum(g_dim_norm2_raw - (g_sum_raw * g_sum_raw) / sizes[:, None], axis=0)
        ssw_raw = float(ssw_dim_raw.sum())
        ssw_z = float(np.sum(g_norm2_z - np.sum(g_sum_z * g_sum_z, axis=1) / sizes))

        # Per-track sum_{j in group(i), j != i} ||x_i - x_j||^2
        # = n_g * ||x_i||^2 + sum_{j in g} ||x_j||^2 - 2 * x_i . sum_{j in g} x_j
        track_cum_count[k] = sizes[inv] - 1
        track_cum_sq_raw[k] = (
            sizes[inv] * norm2_raw
            + g_norm2_raw[inv]
            - 2.0 * np.sum(x_raw * g_sum_raw[inv], axis=1)
        )

        cum_stats.append({
            "depth": k,
            "clusters": int(n_groups),
            "non_singleton_clusters": int(np.sum(sizes > 1)),
            "tracks_in_shared_clusters": int(np.sum(sizes[sizes > 1])),
            "max_cluster_size": int(sizes.max()),
            "pairs": total_pairs,
            "sq_raw": sq_raw,
            "sq_z": sq_z,
            "cos_sum": cos_sum,
            "cos_z_sum": cos_z_sum,
            "ssw_raw": ssw_raw,
            "ssw_z": ssw_z,
            "ssw_dim_raw": ssw_dim_raw,
        })

    all_pairs = cum_stats[0]["pairs"]
    sst_raw = cum_stats[0]["ssw_raw"]
    sst_z = cum_stats[0]["ssw_z"]
    sst_dim_raw = cum_stats[0]["ssw_dim_raw"]

    rng = np.random.default_rng(seed)
    exact_depths = []
    cumulative_depths = []

    for d in range(levels + 1):
        c_cur = cum_stats[d]
        if c_cur["pairs"] > 0:
            c_msq = c_cur["sq_raw"] / c_cur["pairs"]
            c_msq_z = c_cur["sq_z"] / c_cur["pairs"]
            c_cos = c_cur["cos_sum"] / c_cur["pairs"]
            c_cos_z = c_cur["cos_z_sum"] / c_cur["pairs"]
            cumulative_depths.append({
                "min_shared_depth": d,
                "pairs": c_cur["pairs"],
                "pair_share": c_cur["pairs"] / all_pairs,
                "mean_sq_l2": c_msq,
                "rms_l2": float(np.sqrt(max(c_msq, 0.0))),
                "rms_l2_z": float(np.sqrt(max(c_msq_z, 0.0))),
                "cosine_similarity": c_cos,
                "cosine_similarity_z": c_cos_z,
            })
        else:
            cumulative_depths.append({
                "min_shared_depth": d,
                "pairs": 0,
                "pair_share": 0.0,
                "mean_sq_l2": None,
                "rms_l2": None,
                "rms_l2_z": None,
                "cosine_similarity": None,
                "cosine_similarity_z": None,
            })

        if d < levels:
            c_next = cum_stats[d + 1]
            p_cnt = c_cur["pairs"] - c_next["pairs"]
            sq_r = c_cur["sq_raw"] - c_next["sq_raw"]
            sq_z_val = c_cur["sq_z"] - c_next["sq_z"]
            cos_val = c_cur["cos_sum"] - c_next["cos_sum"]
            cos_z_val = c_cur["cos_z_sum"] - c_next["cos_z_sum"]
        else:
            p_cnt = c_cur["pairs"]
            sq_r = c_cur["sq_raw"]
            sq_z_val = c_cur["sq_z"]
            cos_val = c_cur["cos_sum"]
            cos_z_val = c_cur["cos_z_sum"]

        if p_cnt > 0:
            msq = sq_r / p_cnt
            msq_z = sq_z_val / p_cnt
            rms = float(np.sqrt(max(msq, 0.0)))
            rms_z = float(np.sqrt(max(msq_z, 0.0)))
            cos_mean = cos_val / p_cnt
            cos_z_mean = cos_z_val / p_cnt
            l2_dist = _sample_depth_l2(x_raw, codes, d, p_cnt, sample_pairs, rng)
        else:
            msq = rms = rms_z = cos_mean = cos_z_mean = l2_dist = None

        exact_depths.append({
            "shared_depth": d,
            "pairs": int(p_cnt),
            "pair_share": p_cnt / all_pairs,
            "mean_sq_l2": msq,
            "rms_l2": rms,
            "rms_l2_z": rms_z,
            "cosine_similarity": cos_mean,
            "cosine_similarity_z": cos_z_mean,
            "l2_distribution": l2_dist,
        })

    base_rms = exact_depths[0]["rms_l2"]
    base_l2_info = exact_depths[0]["l2_distribution"]
    for row in exact_depths:
        if row["rms_l2"] is not None and base_rms:
            row["rms_l2_reduction_pct"] = 100.0 * (1.0 - row["rms_l2"] / base_rms)
        else:
            row["rms_l2_reduction_pct"] = None
        dist = row["l2_distribution"]
        if dist is not None and base_l2_info is not None and base_l2_info["std_l2"] > 0:
            dist["cohens_d_vs_depth0"] = (
                (base_l2_info["mean_l2"] - dist["mean_l2"]) / base_l2_info["std_l2"]
            )
        elif dist is not None:
            dist["cohens_d_vs_depth0"] = 0.0

    for row in cumulative_depths:
        if row["rms_l2"] is not None and base_rms:
            row["rms_l2_reduction_pct"] = 100.0 * (1.0 - row["rms_l2"] / base_rms)
        else:
            row["rms_l2_reduction_pct"] = None

    # Variance explained by hierarchy level.
    level_variance = []
    for k in range(1, levels + 1):
        c_cur = cum_stats[k]
        k_clusters = c_cur["clusters"]
        r2_raw = 1.0 - c_cur["ssw_raw"] / sst_raw if sst_raw > 0 else 0.0
        if n > k_clusters and sst_raw > 0:
            dof_ratio = (n - 1) / (n - k_clusters)
            adj_r2_raw = 1.0 - (c_cur["ssw_raw"] / sst_raw) * dof_ratio
            adj_r2_z = 1.0 - (c_cur["ssw_z"] / sst_z) * dof_ratio if sst_z > 0 else 0.0
            dim_adj = {
                dim_name: float(1.0 - (c_cur["ssw_dim_raw"][j] / sst_dim_raw[j]) * dof_ratio)
                if sst_dim_raw[j] > 0 else 0.0
                for j, dim_name in enumerate(gems_dims)
            }
        else:
            adj_r2_raw = adj_r2_z = None
            dim_adj = None
        level_variance.append({
            "level": k,
            "clusters": k_clusters,
            "non_singleton_clusters": c_cur["non_singleton_clusters"],
            "tracks_in_shared_clusters": c_cur["tracks_in_shared_clusters"],
            "max_cluster_size": c_cur["max_cluster_size"],
            "r2_raw": float(r2_raw),
            "adj_r2_raw": None if adj_r2_raw is None else float(adj_r2_raw),
            "adj_r2_z": None if adj_r2_z is None else float(adj_r2_z),
            "per_dimension_adj_r2": dim_adj,
        })

    # Per-track exact mean squared distance by exact shared depth.
    track_exact_count = np.empty_like(track_cum_count)
    track_exact_sq = np.empty_like(track_cum_sq_raw)
    for d in range(levels):
        track_exact_count[d] = track_cum_count[d] - track_cum_count[d + 1]
        track_exact_sq[d] = track_cum_sq_raw[d] - track_cum_sq_raw[d + 1]
    track_exact_count[levels] = track_cum_count[levels]
    track_exact_sq[levels] = track_cum_sq_raw[levels]

    has_all = np.all(track_exact_count > 0, axis=0)
    if np.any(has_all):
        means_all = track_exact_sq[:, has_all] / track_exact_count[:, has_all]
        # Ideal: depth 0 > depth 1 > ... > depth L
        strict_mono = np.all(np.diff(means_all, axis=0) < 0, axis=0)
        strict_mono_rate = float(np.mean(strict_mono))
    else:
        strict_mono_rate = None

    has_leaf_and_0 = (track_exact_count[0] > 0) & (track_exact_count[levels] > 0)
    if np.any(has_leaf_and_0):
        m0 = track_exact_sq[0, has_leaf_and_0] / track_exact_count[0, has_leaf_and_0]
        m_leaf = track_exact_sq[levels, has_leaf_and_0] / track_exact_count[levels, has_leaf_and_0]
        leaf_closer_rate = float(np.mean(m_leaf < m0))
    else:
        leaf_closer_rate = None

    rms_seq = [r["rms_l2"] for r in exact_depths]
    cos_seq = [r["cosine_similarity"] for r in exact_depths]
    cos_z_seq = [r["cosine_similarity_z"] for r in exact_depths]
    adj_seq = [r["adj_r2_raw"] for r in level_variance]
    rms_mono = all(v is not None for v in rms_seq) and all(
        rms_seq[i] > rms_seq[i + 1] for i in range(levels)
    )
    cos_mono = all(v is not None for v in cos_seq) and all(
        cos_seq[i] < cos_seq[i + 1] for i in range(levels)
    )
    cos_z_mono = all(v is not None for v in cos_z_seq) and all(
        cos_z_seq[i] < cos_z_seq[i + 1] for i in range(levels)
    )
    adj_mono = all(v is not None for v in adj_seq) and all(
        adj_seq[i] < adj_seq[i + 1] for i in range(len(adj_seq) - 1)
    )

    report = {
        "semantic_ids_file": str(id_file),
        "semantic_ids_sha256": digest(id_file),
        "total_semantic_id_tracks": len(id_tracks),
        "matched_tracks": n,
        "code_length": code_width,
        "hierarchy_levels": levels,
        "gems_dimensions": d_gems,
        "monotonicity": {
            "rms_l2_strictly_decreasing": rms_mono,
            "cosine_strictly_increasing": cos_mono,
            "cosine_z_strictly_increasing": cos_z_mono,
            "adj_r2_strictly_increasing": adj_mono,
            "tracks_with_neighbors_at_all_depths": int(np.sum(has_all)),
            "per_track_strict_monotonic_rate": strict_mono_rate,
            "random_baseline_strict_monotonic_rate": float(1.0 / np.prod(np.arange(1, levels + 2))),
            "tracks_with_leaf_neighbors": int(np.sum(has_leaf_and_0)),
            "per_track_leaf_closer_than_depth0_rate": leaf_closer_rate,
        },
        "by_exact_shared_depth": exact_depths,
        "by_min_shared_depth": cumulative_depths,
        "variance_explained_by_level": level_variance,
    }
    if permutations is not None:
        report["code_sharing"] = evaluate_code_sharing(codes, x_raw, permutations, seed)
    return report


def discover_catalogues(summary=None, embedding=None, custom_files=None, include_all=False):
    if custom_files:
        items = []
        for raw in custom_files:
            path = Path(raw).expanduser()
            if path.is_dir():
                path = path / "semantic_ids.jsonl"
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Semantic ID file not found: {path}")
            label = path.parent.relative_to(IDS).as_posix() if path.is_relative_to(IDS) else path.stem
            items.append((label, path))
        return items

    if include_all:
        found = sorted(IDS.glob("*/*/semantic_ids.jsonl"))
        if not found:
            raise FileNotFoundError(f"No Semantic ID files found under {IDS}")
        return [(p.parent.relative_to(IDS).as_posix(), p) for p in found]

    summaries = [summary] if summary else ["qwen"]
    embeddings = [embedding] if embedding else ["flant5xl", "openai"]
    items = []
    for s_name in summaries:
        for e_name in embeddings:
            candidate = IDS / s_name / e_name / "semantic_ids.jsonl"
            if candidate.is_file():
                items.append((f"{s_name}/{e_name}", candidate))
            elif embedding is not None or summary is not None:
                raise FileNotFoundError(f"Semantic ID file not found: {candidate}")
    if not items:
        raise FileNotFoundError(f"No matching Semantic ID files found under {IDS}")
    return items


def save_emoeval_outputs(output_dir, gems_info, results):
    save_json(output_dir / "summary.json", {"target": gems_info, "gems": gems_info, "catalogues": results})
    sharing = [{"catalogue": label, "matched_tracks": report["matched_tracks"], **row}
               for label, report in results.items() for row in report.get("code_sharing", [])]
    if sharing:
        with atomic(output_dir / "code_sharing.csv") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sharing[0]))
            writer.writeheader()
            writer.writerows(sharing)
    fieldnames = [
        "catalogue", "matched_tracks", "shared_depth", "pairs", "pair_share",
        "rms_l2", "rms_l2_z", "rms_l2_reduction_pct", "mean_l2", "median_l2",
        "cohens_d_vs_depth0", "cosine_similarity", "cosine_similarity_z",
        "level_clusters", "level_adj_r2_raw", "level_adj_r2_z",
    ]
    with atomic(output_dir / "comparison.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for label, report in results.items():
            var_by_lvl = {row["level"]: row for row in report["variance_explained_by_level"]}
            for row in report["by_exact_shared_depth"]:
                d = row["shared_depth"]
                dist = row["l2_distribution"] or {}
                lvl = var_by_lvl.get(d, {})
                writer.writerow({
                    "catalogue": label,
                    "matched_tracks": report["matched_tracks"],
                    "shared_depth": d,
                    "pairs": row["pairs"],
                    "pair_share": f'{row["pair_share"]:.8f}',
                    "rms_l2": "" if row["rms_l2"] is None else f'{row["rms_l2"]:.6f}',
                    "rms_l2_z": "" if row["rms_l2_z"] is None else f'{row["rms_l2_z"]:.6f}',
                    "rms_l2_reduction_pct": (
                        "" if row["rms_l2_reduction_pct"] is None
                        else f'{row["rms_l2_reduction_pct"]:.4f}'
                    ),
                    "mean_l2": "" if "mean_l2" not in dist else f'{dist["mean_l2"]:.6f}',
                    "median_l2": "" if "median_l2" not in dist else f'{dist["median_l2"]:.6f}',
                    "cohens_d_vs_depth0": (
                        "" if "cohens_d_vs_depth0" not in dist
                        else f'{dist["cohens_d_vs_depth0"]:.6f}'
                    ),
                    "cosine_similarity": (
                        "" if row["cosine_similarity"] is None
                        else f'{row["cosine_similarity"]:.6f}'
                    ),
                    "cosine_similarity_z": (
                        "" if row["cosine_similarity_z"] is None
                        else f'{row["cosine_similarity_z"]:.6f}'
                    ),
                    "level_clusters": lvl.get("clusters", ""),
                    "level_adj_r2_raw": (
                        "" if lvl.get("adj_r2_raw") is None else f'{lvl["adj_r2_raw"]:.6f}'
                    ),
                    "level_adj_r2_z": (
                        "" if lvl.get("adj_r2_z") is None else f'{lvl["adj_r2_z"]:.6f}'
                    ),
                })
