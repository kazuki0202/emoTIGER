"""Verify common-track comparisons and Spotify/MUSE matched-subset selection."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import emoeval


class EmoEvalCliTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.ids = self.folder / "ids.jsonl"
        self.ids.write_text("".join(json.dumps({"track_id": track, "codes": [index % 2]}) + "\n"
                                    for index, track in enumerate(("A", "B", "C"))), encoding="utf-8")
        self.tracks = ["A", "B", "C", "D"]
        self.matrix = np.array([[0.1, 0.2], [0.2, 0.4], [0.7, 0.8], [0.8, 0.9]])
        self.info = {"target": "valence-energy", "raw_rows": 4}

    def _run(self, extra):
        with (patch("sys.argv", ["emoeval.py", "--target", "valence-energy", *extra]),
              patch.object(emoeval, "discover_catalogues", return_value=[("toy", self.ids)]),
              patch.object(emoeval, "load_valence_energy",
                           return_value=(self.tracks, ["valence", "energy"], self.matrix, self.info)),
              patch.object(emoeval, "evaluate_catalogue", return_value={"code_sharing": []}) as evaluate,
              patch.object(emoeval, "save_emoeval_outputs") as save,
              patch.object(emoeval, "save_muse_matches") as save_matches,
              patch.object(emoeval, "print_report"), contextlib.redirect_stdout(io.StringIO())):
            emoeval.main()
        return evaluate.call_args.kwargs, save.call_args.args[1], save_matches

    def test_spotify_uses_common_tracks_and_permutation_tests(self):
        arguments, info, save_matches = self._run(["--permutations", "19"])
        self.assertEqual(arguments["gems_tracks"], ["A", "B", "C"])
        np.testing.assert_array_equal(arguments["gems_matrix"], self.matrix[:3])
        self.assertEqual(arguments["permutations"], 19)
        self.assertEqual(info["retained_rows"], 3)
        self.assertEqual(info["catalogue_overlap"], {"toy": 3})
        save_matches.assert_not_called()

    def test_muse_subset_keeps_spotify_vectors_and_aligns_correspondences(self):
        matches = [{"track_id": "C", "muse_id": "mC"}, {"track_id": "A", "muse_id": "mA"}]
        with patch.object(emoeval, "load_muse", return_value=(
                ["C", "A"], ["valence_tags"], np.array([[8.0], [9.0]]), {"sha256": "test"}, matches)):
            arguments, info, save_matches = self._run(["--muse-matched", "--permutations", "0"])
        self.assertEqual(arguments["gems_tracks"], ["A", "C"])
        np.testing.assert_array_equal(arguments["gems_matrix"], self.matrix[[0, 2]])
        self.assertEqual(arguments["permutations"], 0)
        self.assertEqual(info["muse_subset"], {"sha256": "test"})
        self.assertEqual(save_matches.call_args.args[1], [matches[1], matches[0]])

    def test_muse_matched_rejects_other_targets(self):
        with (patch("sys.argv", ["emoeval.py", "--target", "muse", "--muse-matched"]),
              contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error):
            emoeval.main()
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
