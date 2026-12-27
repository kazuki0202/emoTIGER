"""The curve viewer works with the standard library and saved files alone."""

import json
import tempfile
import unittest
from pathlib import Path

from learning_curve import collect, read_run, render


class CurveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.summary = self.folder / "training.json"
        self.log = self.folder / "run.log"

    def test_legacy_summary_does_not_invent_missing_epochs(self):
        self.summary.write_text(json.dumps({
            "epochs": 10, "validation_loss": 2.5, "best_epoch": 6, "best_loss": 2.2,
        }))
        run = read_run(self.folder)
        self.assertEqual(run["best"], 6)
        self.assertEqual(run["rows"], [{"epoch": 6, "validation_loss": 2.2},
                                       {"epoch": 10, "validation_loss": 2.5}])

    def test_log_resume_and_full_precision_history(self):
        self.log.write_text(
            "tiger device=cpu\nEpoch 1/2  validation_loss=3e+00  best_epoch=1\n"
            "Epoch 2/2  validation_loss=2.123457  best_epoch=2  patience=0/5\n"
            "Epoch 3/3  validation_loss=2.5  best_epoch=2  early stopping\n"
        )
        self.summary.write_text(json.dumps({
            "epochs": 3, "validation_loss": 2.5, "best_epoch": 2, "best_loss": 2.12345678,
            "history": [{"epoch": 3, "train_loss": 1.8, "validation_loss": 2.5}],
        }))
        runs = collect(self.folder)
        self.assertEqual(runs, collect(self.log))
        self.assertEqual(runs, collect(self.summary))
        self.assertEqual(len(runs), 1)
        self.assertEqual(next(iter(runs.values()))["rows"], [
            {"epoch": 1, "validation_loss": 3.0},
            {"epoch": 2, "validation_loss": 2.12345678},
            {"epoch": 3, "train_loss": 1.8, "validation_loss": 2.5},
        ])

    def test_log_only_and_empty_trials(self):
        self.log.write_text("initializing\n")
        with self.assertRaisesRegex(ValueError, "エポック"):
            collect(self.folder)
        for trial in ("base", "trial"):
            model = self.folder / trial / "tiger"
            model.mkdir(parents=True)
            (model / "run.log").write_text("Epoch 1/10  validation_loss=4.8  best_epoch=1\n")
        runs = collect(self.folder)
        self.assertEqual(len(runs), 2)
        self.assertTrue(all(run["best"] == 1 for run in runs.values()))
        html = render(runs)
        self.assertIn('"validation_loss": 4.8', html)
        self.assertNotIn("__RUNS__", html)

    def test_render_escapes_html_in_names(self):
        name = "</script><script>alert(1)</script>"
        self.assertNotIn(name, render({name: {}}))
