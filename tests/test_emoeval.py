"""Verify exact GEMS hierarchy metrics and row-shift alignment."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.emoeval import evaluate_catalogue, load_gems, load_valence_energy, save_emoeval_outputs


class EmoEvalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def _write_gems(self, rows, filename="id_gems.tsv"):
        path = self.folder / filename
        header = "id\t" + "\t".join(str(i) for i in range(9))
        lines = [header]
        for tid, vec in rows:
            lines.append(tid + "\t" + "\t".join(f"{v:.8f}" for v in vec))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _write_ids(self, rows, deduplicated=True):
        path = self.folder / "semantic_ids.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for tid, codes in rows:
                stream.write(json.dumps({"track_id": tid, "codes": codes}) + "\n")
        if deduplicated:
            path.with_suffix(".metrics.json").write_text(
                json.dumps({"deduplicated": True}), encoding="utf-8"
            )
        return path

    def test_exact_pairwise_metrics_match_brute_force_and_monotonic_hierarchy(self):
        rng = np.random.default_rng(7)
        gems_rows = []
        id_rows = []
        idx = 0
        # Build a 2-level hierarchy (+ dedup ordinal) where deeper shared prefixes have tighter GEMS clusters.
        for c1 in range(3):
            center1 = np.zeros(9)
            center1[c1 * 3:(c1 + 1) * 3] = 4.0
            for c2 in range(2):
                center2 = center1.copy()
                center2[c2] += 1.2
                for dup in range(3):
                    tid = f"T{idx:03d}"
                    vec = center2 + rng.normal(0.0, 0.08, size=9)
                    gems_rows.append((tid, vec))
                    id_rows.append((tid, [c1, c2, dup]))
                    idx += 1

        gems_path = self._write_gems(gems_rows)
        id_path = self._write_ids(id_rows, deduplicated=True)
        tracks, dims, matrix, _ = load_gems(gems_path, mode="raw")
        report = evaluate_catalogue(id_path, tracks, dims, matrix, sample_pairs=5000, seed=42)

        self.assertEqual(report["hierarchy_levels"], 2)
        self.assertTrue(report["monotonicity"]["rms_l2_strictly_decreasing"])
        self.assertTrue(report["monotonicity"]["cosine_strictly_increasing"])
        self.assertTrue(report["monotonicity"]["adj_r2_strictly_increasing"])
        self.assertEqual(report["monotonicity"]["per_track_strict_monotonic_rate"], 1.0)

        # Brute-force all pairs to verify exact sufficient-statistics formulas.
        codes = [r[1][:2] for r in id_rows]
        vecs = matrix
        norms = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        by_d_sq = {0: [], 1: [], 2: []}
        by_d_cos = {0: [], 1: [], 2: []}
        for i, j in itertools.combinations(range(len(id_rows)), 2):
            if codes[i][0] != codes[j][0]:
                d = 0
            elif codes[i][1] != codes[j][1]:
                d = 1
            else:
                d = 2
            by_d_sq[d].append(float(np.sum((vecs[i] - vecs[j]) ** 2)))
            by_d_cos[d].append(float(norms[i] @ norms[j]))

        for d, row in enumerate(report["by_exact_shared_depth"]):
            self.assertEqual(row["pairs"], len(by_d_sq[d]))
            self.assertAlmostEqual(row["mean_sq_l2"], float(np.mean(by_d_sq[d])), places=10)
            self.assertAlmostEqual(row["cosine_similarity"], float(np.mean(by_d_cos[d])), places=10)

        out = self.folder / "out"
        save_emoeval_outputs(out, {"mode": "raw"}, {"toy": report})
        self.assertTrue((out / "summary.json").is_file())
        self.assertTrue((out / "comparison.csv").is_file())

    def test_detects_and_realigns_two_missing_track_shift(self):
        rng = np.random.default_rng(123)
        raw_dir = self.folder / "music4all"
        raw_dir.mkdir()
        n_total = 120
        all_ids = [f"ID{i:04d}" for i in range(n_total)]
        energy = rng.uniform(0.0, 1.0, size=n_total)
        valence = rng.uniform(0.0, 1.0, size=n_total)

        # Write id_information.csv and id_metadata.csv
        (raw_dir / "id_information.csv").write_text(
            "id\tartist\tsong\n" + "\n".join(f"{t}\tA\tS" for t in all_ids) + "\n",
            encoding="utf-8",
        )
        meta_lines = ["id\tdanceability\tenergy\tvalence\ttempo\tmode\tpopularity\tduration_ms\trelease"]
        for i, tid in enumerate(all_ids):
            meta_lines.append(f"{tid}\t0.5\t{energy[i]:.6f}\t{valence[i]:.6f}\t120.0\t1\t50\t200000\t2000")
        (raw_dir / "id_metadata.csv").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

        # True GEMS strongly determined by energy and valence
        true_gems = np.column_stack([
            2.0 * energy + rng.normal(0, 0.03, n_total),
            -2.0 * energy + rng.normal(0, 0.03, n_total),
            2.0 * valence + rng.normal(0, 0.03, n_total),
            -2.0 * valence + rng.normal(0, 0.03, n_total),
            energy + valence + rng.normal(0, 0.03, n_total),
            energy - valence + rng.normal(0, 0.03, n_total),
            -energy + rng.normal(0, 0.03, n_total),
            valence + rng.normal(0, 0.03, n_total),
            0.5 * energy + rng.normal(0, 0.03, n_total),
        ])

        # Seed block: 20 sorted subset tracks; Rest block: 100 tracks with 2 omitted features and truncated IDs!
        seed_idx = list(range(5, 105, 5))  # 20 tracks, sorted, ends at ID0100
        seed_set = set(seed_idx)
        rem_idx = [i for i in range(n_total) if i not in seed_set]  # starts at ID0000 < ID0100 -> reset!
        drop_pos = {25, 65}
        shifted_rows = [(all_ids[i], true_gems[i]) for i in seed_idx]
        kept_vecs = [true_gems[rem_idx[pos]] for pos in range(len(rem_idx)) if pos not in drop_pos]
        for tid, vec in zip([all_ids[i] for i in rem_idx[:-2]], kept_vecs):
            shifted_rows.append((tid, vec))

        gems_path = self._write_gems(shifted_rows, "shifted_gems.tsv")
        tracks, _, matrix, info = load_gems(gems_path, mode="aligned", boundary_margin=0, raw_dir=raw_dir)
        self.assertTrue(info["shift_detected"])
        self.assertTrue(info["alignment_applied"])
        self.assertEqual(
            info["estimated_omitted_track_ids"],
            [all_ids[rem_idx[25]], all_ids[rem_idx[65]]],
        )
        true_map = {all_ids[i]: true_gems[i] for i in range(n_total)}
        for tid, vec in zip(tracks, matrix):
            np.testing.assert_allclose(vec, true_map[tid], atol=1e-7)

        ve_tracks, ve_dims, ve_matrix, ve_info = load_valence_energy(raw_dir=raw_dir)
        self.assertEqual(ve_tracks, all_ids)
        self.assertEqual(ve_dims, ["valence", "energy"])
        self.assertEqual(ve_info["retained_rows"], n_total)
        np.testing.assert_allclose(ve_matrix[:, 0], valence, atol=1e-6)
        np.testing.assert_allclose(ve_matrix[:, 1], energy, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
