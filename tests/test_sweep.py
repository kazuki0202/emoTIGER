"""TIGER comparisons with a tiny local split and two real worker processes."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from main import main, parser
from script import experiment
from script.common import digest
from script.history import prepare
from script.settings import load_plan


class SweepTest(unittest.TestCase):
    def setUp(self):
        environment = patch("main.load_environment")
        environment.start()
        self.addCleanup(environment.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "study.yaml"

    def plan(self, text, *args):
        self.path.write_text(text, encoding="utf-8")
        return load_plan(parser().parse_args(["run", "-c", str(self.path), *args]))

    def test_example_grid(self):
        plan = load_plan(parser().parse_args(["check", "-c", "tiger_sweep"]))
        reference = load_plan(parser().parse_args(["check", "-c", "tiger_template"]))
        self.assertEqual(plan.id_file, reference.id_file)
        self.assertEqual(len(plan.variants), 64)
        self.assertEqual(next(iter(plan.variants)), "trial_02154fd8a76771fb")
        self.assertEqual({v["learning_rate"] for v in plan.variants.values()}, {0.001, 0.0005})
        self.assertEqual({v["architecture"]["nhead"] for v in plan.variants.values()}, {8, 16})
        self.assertEqual(parser().parse_args(["run", "--njobs", "2"]).jobs, 2)

    def test_invalid_sweep_rejected_before_training(self):
        for text in (
            "sweep: null", "sweep: []", "sweep: {}", "sweep: {batch_size: []}",
            "sweep: {learning_rate: [0.001, 0]}", "sweep: {learning_rate: [1e-3, 0.001]}",
            "sweep: {architecture: {nhead: [4, 3]}}", "sweep: {beam_size: [50, 10]}",
            "sweep: {ks: [5, 10]}", "sweep: {archtecture: [1]}", "sweep: [{lr: 1}]",
            "sweep: [{name: a}, {name: A}]", "sweep: [{name: ../other}]",
            "sweep: [{name: NUL}]", "models: all\nsweep: [{name: a}]",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.plan(text)
        with self.assertRaisesRegex(ValueError, "--jobs"):
            self.plan("epochs: 1", "--jobs", "2")
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            parser().parse_args(["run", "-j", "0"])

    def prepare_data(self):
        torch.set_num_threads(1)
        (self.root / "id_information.csv").write_text("id\nA\nB\nC\n", encoding="utf-8")
        (self.root / "listening_history.csv").write_text(
            "user,song,timestamp\nu,A,2019-01-31 23:58\nu,B,2019-01-31 23:59\n"
            "u,C,2019-02-01 00:00\nu,A,2019-02-28 23:59\n"
            "u,B,2019-03-01 00:00\nu,C,2019-03-01 00:01\n", encoding="utf-8")
        (self.root / "ids.jsonl").write_text("".join(
            json.dumps({"track_id": t, "codes": [i]}) + "\n" for i, t in enumerate("ABC")),
            encoding="utf-8")
        split = self.root / "split.npz"
        prepare(self.root, split)
        for target, value in (("script.settings.SPLIT", split), ("script.experiment.RAW", self.root),
                              ("script.experiment.RECOMMENDATIONS", self.root / "recommendations")):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return """
semantic_ids: ids.jsonl
min_history: [1, 2]
experiment: {device: cpu, epochs: 1, ks: [1, 2]}
tiger:
  beam_size: 3
  architecture: {d_model: 8, nhead: 2, num_encoder_layers: 1, num_decoder_layers: 1, dim_feedforward: 16}
"""

    def test_parallel_run_and_replay(self):
        plan = self.plan(self.prepare_data() + """
sweep:
  - name: reference
  - name: smaller
    learning_rate: 0.0005
    architecture: {d_model: 4}
""")
        check = experiment.run("check", plan, jobs=2)
        self.assertEqual((check["conditions"], check["jobs"]), (2, 2))
        self.assertTrue(Path(check["comparison"]).is_relative_to(self.root / "recommendations"))
        self.assertFalse(Path(check["output"]).exists())
        output = self.root / "my results"
        args = ["main.py", "run", "-c", str(self.path), "--jobs", "2", "--output", str(output)]
        with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO) as stdout:
            main()
        self.assertIn("Recall@2", stdout.getvalue())
        self.assertIn("CatalogCoverage@2", stdout.getvalue())
        self.assertIn("learning_rate", stdout.getvalue())
        with (output / "comparison.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([(row["condition"], row["min_history"]) for row in rows],
                         [("reference", "1"), ("reference", "2"), ("smaller", "1"), ("smaller", "2")])
        for row in rows:
            folder = output / row["condition"] / "tiger"
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["best_epoch"], "1")
            self.assertEqual(row["nhead"], "2")
            self.assertEqual(row["d_model"], "4" if row["condition"] == "smaller" else "8")
            snapshot = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
            self.assertEqual(snapshot["tiger"], plan.variants[row["condition"]])
            self.assertIn("Epoch 1/1", (folder / "run.log").read_text(encoding="utf-8"))
            target = folder / ("min" + row["min_history"]) / "evaluation.json"
            score = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(score["checkpoint_sha256"], digest(folder / "best.pt"))
            self.assertEqual(float(row["users"]), score["users"])
            self.assertEqual(int(row["queries"]), score["queries"])
            self.assertEqual(row["baseline"], "reference")
            reference = rows[int(row["min_history"]) - 1]
            for key in ("Recall@1", "Recall@2", "NDCG@1", "NDCG@2",
                        "CatalogCoverage@1", "CatalogCoverage@2"):
                self.assertEqual(float(row[key]), score[key])
                self.assertEqual(float(row["delta_" + key]), score[key] - float(reference[key]))
            self.assertAlmostEqual(float(row["delta_best_loss"]),
                                   float(row["best_loss"]) - float(reference["best_loss"]))

        before = digest(output / "comparison.csv")
        with patch.object(experiment, "train", side_effect=AssertionError("unexpected training")):
            self.assertEqual(experiment.run("evaluate", plan, output=output)["failed"], 0)
        self.assertEqual(before, digest(output / "comparison.csv"))
        self.assertEqual(experiment.run("run", plan, output=output)["failed"], 0)
        self.assertEqual(before, digest(output / "comparison.csv"))

    def test_grid_labels_are_stable_when_baseline_changes(self):
        common = self.prepare_data()
        original = self.plan(common + "\nsweep: {learning_rate: [0.001, 0.0005]}")
        result = experiment.run("run", original)
        self.assertEqual(result["failed"], 0)
        before = {name: digest(Path(result["file"]).parent / name / "tiger" / "best.pt")
                  for name in original.variants}
        swapped = self.plan(common + "\nsweep: {learning_rate: [0.0005, 0.001]}")
        self.assertEqual(list(swapped.variants), list(reversed(original.variants)))
        with patch.object(experiment, "train", side_effect=AssertionError("unexpected training")):
            result = experiment.run("evaluate", swapped)
        self.assertEqual(result["failed"], 0)
        with Path(result["file"]).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                self.assertEqual(row["baseline"], next(iter(swapped.variants)))
                folder = Path(result["file"]).parent / row["condition"] / "tiger"
                self.assertEqual(before[row["condition"]], digest(folder / "best.pt"))

    def test_shorter_schedule_cannot_reuse_a_later_checkpoint(self):
        common = self.prepare_data()
        plan = self.plan(common + "\nsweep: [{name: base, epochs: 2}]")
        self.assertEqual(experiment.run("run", plan)["failed"], 0)
        shorter = self.plan(common + "\nsweep: [{name: base, epochs: 1}]")
        result = experiment.run("run", shorter)
        self.assertEqual(result["failed"], 1)
        self.assertIn("schedule", result["rows"][0]["error"])

    def test_failure_keeps_other_scores_and_returns_nonzero(self):
        plan = self.plan(self.prepare_data() + "\nsweep: [{name: bad}, {name: good, epochs: 2}]")
        original = experiment.train

        def train(folder, *args):
            if folder.parent.name == "bad":
                raise FloatingPointError("non-finite loss")
            return original(folder, *args)

        with (patch.object(experiment, "train", side_effect=train),
              patch("sys.argv", ["main.py", "run", "-c", str(self.path), "--min-history", "1"]),
              patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as exit):
            main()
        self.assertEqual(exit.exception.code, 1)
        comparison = Path(experiment.run("check", plan)["comparison"])
        with comparison.open(encoding="utf-8", newline="") as stream:
            bad, good = csv.DictReader(stream)
        self.assertEqual((bad["status"], bad["Recall@1"]), ("failed", ""))
        self.assertIn("non-finite loss", bad["error"])
        self.assertEqual((good["status"], good["epochs_trained"]), ("ok", "2"))
        self.assertEqual(good["delta_Recall@1"], "")
