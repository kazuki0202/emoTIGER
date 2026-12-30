"""Verify MUSE matching and exact emotion distances with track-level shuffling."""

import csv
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.emotion_distance import adjust_sharing_pvalues, evaluate_code_sharing
from script.muse import MUSE_DIMENSIONS, load_muse, save_muse_matches


class MuseTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def _write(self, name, fields, rows, delimiter=","):
        path = self.folder / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter=delimiter)
            writer.writerow(fields)
            writer.writerows(rows)
        return path

    def _fixtures(self):
        self._write("id_information.csv", ["id", "artist", "song"], [
            ["B", "Artist B", "Song B"], ["A", "Artist A", "Song A"],
            ["C", "Artist C", "Song C"], ["D", "Artist C", "Song C"],
            ["E", "Artist E", "Song E"],
        ], "\t")
        self._write("id_metadata.csv", ["id", "spotify_id"], [
            ["A", "s1"], ["B", "s2"], ["C", "s3"], ["D", "s3"], ["E", "s4"],
        ], "\t")
        return self._write("muse.csv", ["id", "track", "artist", "spotify_id", *MUSE_DIMENSIONS], [
            ["1", "Song A", "Artist A", "s1", 1, 2, 3],
            ["2", "Song B", "Artist B", "s2", 4, 5, 6],
            ["3", "Song C", "Artist C", "s3", 7, 8, 9],
            ["4", "Song E", "Artist E", "s4", 3, 2, 1],
            ["5", "Song E", "Artist E", "s4", 6, 5, 4],
            ["6", "Song A", "Artist A", "", 9, 9, 9],
            ["7", "Unmatched", "Artist", "s9", 1, 1, 1],
        ])

    def test_only_one_to_one_spotify_matches_are_used_and_exported(self):
        path = self._fixtures()
        tracks, dimensions, matrix, info, matches = load_muse(path, self.folder)
        self.assertEqual(tracks, ["A", "B"])
        self.assertEqual(dimensions, list(MUSE_DIMENSIONS))
        np.testing.assert_array_equal(matrix, [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(info["shared_spotify_ids"], 4)
        self.assertEqual(info["ambiguous_spotify_ids_excluded"], 2)
        self.assertEqual(info["muse_rows_without_spotify_id"], 1)
        save_muse_matches(self.folder / "out", matches)
        with (self.folder / "out" / "matched_tracks.csv").open(encoding="utf-8", newline="") as stream:
            exported = list(csv.DictReader(stream))
        self.assertEqual([row["muse_id"] for row in exported], ["1", "2"])

    def test_nonfinite_emotions_are_rejected(self):
        path = self._fixtures()
        path.write_text(path.read_text(encoding="utf-8").replace("s1,1,2,3", "s1,nan,2,3"),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            load_muse(path, self.folder)

    def test_exact_shared_and_nonshared_distances_match_all_pairs(self):
        codes = np.array([[0, 0], [0, 0], [0, 1], [1, 0], [1, 0], [1, 1]])
        matrix = np.array([[0, 0, 3], [0.1, 0, 3], [0.9, 0.4, 3],
                           [4, 3, 3], [4.1, 3.2, 3], [5, 3.6, 3]])
        std = matrix.std(axis=0)
        standardized = (matrix - matrix.mean(axis=0)) / np.where(std == 0, 1, std)
        rows = evaluate_code_sharing(codes, matrix, permutations=0)
        for row in rows:
            shared, different = [], []
            for first, second in itertools.combinations(range(len(matrix)), 2):
                level = row["level"]
                same = (np.array_equal(codes[first, :level], codes[second, :level])
                        if row["kind"] == "prefix" else codes[first, level - 1] == codes[second, level - 1])
                (shared if same else different).append((first, second))
            self.assertEqual(row["shared_pairs"], len(shared))
            self.assertEqual(row["different_pairs"], len(different))
            for name, values in (("raw", matrix), ("z", standardized)):
                for category, pairs in (("shared", shared), ("different", different)):
                    expected = np.sqrt(np.mean([np.sum((values[first] - values[second]) ** 2)
                                                for first, second in pairs]))
                    self.assertAlmostEqual(row[f"{category}_rms_l2_{name}"], expected, places=10)

    def test_track_permutation_detects_separated_groups_and_is_reproducible(self):
        codes = np.repeat(np.arange(3), 20)[:, None]
        matrix = codes * 20 + np.random.default_rng(1).normal(size=(60, 3))
        rows = evaluate_code_sharing(codes, matrix, permutations=99, seed=7)
        self.assertEqual(rows, evaluate_code_sharing(codes, matrix, permutations=99, seed=7))
        self.assertEqual(rows[0]["p_value"], 0.01)
        self.assertGreater(rows[0]["reduction_pct_z"], 80)
        adjust_sharing_pvalues({"toy": {"code_sharing": rows}})
        self.assertEqual(rows[0]["p_value_holm"], 0.02)

    def test_empty_pair_groups_and_constant_emotions(self):
        matrix = np.ones((4, 3))
        for codes in (np.zeros((4, 1), dtype=int), np.arange(4)[:, None]):
            for row in evaluate_code_sharing(codes, matrix, permutations=9):
                self.assertIsNone(row["p_value"])
                self.assertIsNone(row["reduction_pct_z"])
        codes = np.array([[0], [0], [1], [1]])
        rows = evaluate_code_sharing(codes, matrix, permutations=9)
        self.assertEqual(rows[0]["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
