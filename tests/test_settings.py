"""Experiment files, explicit Semantic IDs and multi-condition evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from main import load_plan, parser
from script import experiment
from script.common import IDS, SPLIT, config, digest, records
from script.history import Split, prepare


class ExperimentSettingsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config_path = self.root / "small.yaml"

    def load(self, text, *extras, command="run"):
        self.config_path.write_text(text, encoding="utf-8")
        return load_plan(parser().parse_args([command, "-c", str(self.config_path), *extras]))

    def test_defaults_and_standalone_files(self):
        default = load_plan(parser().parse_args(["run"]))
        self.assertEqual(default.name, "default")
        self.assertEqual(default.id_file, IDS / "qwen/flant5xl/semantic_ids.jsonl")
        self.assertEqual(default.model_config("tiger"), {**config("experiment"), **config("tiger")})
        for method in ("tiger", "sasrec", "gru4rec", "p5"):
            plan = load_plan(parser().parse_args(["--config", method, "check"]))
            self.assertEqual(plan.methods, [method])

    def test_precedence_and_nested_defaults(self):
        plan = self.load("""
name: original
models: [tiger, sasrec]
summary: gemma
embedding: flant5xl
min_history: [1, 5]
epochs: 3
batch_size: 16
tiger:
  epochs: 7
  batch_size: 8
  learning_rate: 1e-3
  architecture:
    num_encoder_layers: 2
""", "--name", "override", "--summary", "qwen", "--embedding", "openai", "--min-history", "4")
        self.assertEqual((plan.name, plan.minimums), ("override", [4]))
        self.assertEqual(plan.id_file, IDS / "qwen/openai/semantic_ids.jsonl")
        self.assertEqual(plan.methods, ["tiger", "sasrec"])
        self.assertEqual(plan.model_config("sasrec")["epochs"], 3)
        self.assertEqual(plan.model_config("sasrec")["batch_size"], 16)
        cfg = plan.model_config("tiger")
        self.assertEqual(cfg["batch_size"], 8)
        self.assertEqual(cfg["epochs"], 7)
        self.assertEqual(cfg["learning_rate"], 0.001)
        self.assertEqual(cfg["architecture"]["nhead"], config("tiger")["architecture"]["nhead"])
        self.assertEqual(cfg["architecture"]["num_encoder_layers"], 2)

    def test_selecting_inputs_and_separate_artifacts(self):
        plan = self.load("semantic_ids: {summary: voxtral, embedding: flant5xl}\nmax_history: 4")
        self.assertEqual(plan.split_path, SPLIT)
        self.assertEqual(plan.id_file, IDS / "voxtral/flant5xl/semantic_ids.jsonl")
        self.assertNotEqual(self.load("session_minutes: 60").split_path, SPLIT)
        changed = self.load("summary: voxtral\nrq_kmeans: {codebook_size: 32}")
        self.assertNotEqual(changed.id_file, plan.id_file)
        self.assertEqual(changed.embedding_dir, plan.embedding_dir)
        self.assertEqual(self.load("model: gru4rec", "sasrec").methods, ["sasrec"])

    def test_bad_options(self):
        for text in ("epohs: 2", "models: []", "min_history: [1, 1]", "ks: [0]",
                     "tiger: {architecture: {nhead: 3}}", "semantic_ids: missing.jsonl",
                     "tiger: {precision: wrong}", "tiger: {max_examples: 0}",
                     "tiger: {max_examples: true}", "tiger: {shuffle_buffer: -1}",
                     "epochs: true", "validation_start: 2020-01-01", "batch_size: -1",
                     "tiger: {architecture: {layerz: 1}}", "experiment: [bad"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.load(text)
        with self.assertRaises(ValueError):
            self.load("epochs: 2", "--min-history", "0")

    def test_train_once_and_reuse_snapshot(self):
        torch.set_num_threads(1)
        (self.root / "id_information.csv").write_text("id\nA\nB\nC\n", encoding="utf-8")
        (self.root / "listening_history.csv").write_text(
            "user,song,timestamp\n"
            "u,A,2019-01-31 23:57\nu,B,2019-01-31 23:58\nu,C,2019-01-31 23:59\n"
            "u,A,2019-02-01 00:00\nu,C,2019-02-28 23:59\n"
            "u,A,2019-03-01 00:00\nu,B,2019-03-01 00:01\n", encoding="utf-8")
        ids = self.root / "catalogue.jsonl"
        ids.write_text("".join(json.dumps({"track_id": t, "codes": [0], "dedup_code": i}) + "\n"
                               for i, t in enumerate("ABC")), encoding="utf-8")
        data = self.root / "data.npz"
        prepare(self.root, data)
        original = digest(data)
        with (patch("script.settings.SPLIT", data), patch.object(experiment, "RAW", self.root),
              patch.object(experiment, "RECOMMENDATIONS", self.root / "runs"),
              patch.object(experiment, "train", wraps=experiment.train) as train):
            plan = self.load("""
models: [tiger, sasrec]
semantic_ids: catalogue.jsonl
min_history: [1, 2]
max_history: 1
epochs: 1
device: cpu
ks: [1, 2]
tiger: {beam_size: 3}
""")
            self.assertEqual(plan.id_file, ids)
            self.assertEqual(experiment.run("check", plan)["test"], {"1": 2, "2": 1})
            with patch("script.evaluation.records", wraps=records) as reads:
                results = experiment.run("run", plan)
                self.assertEqual(reads.call_count, 2)
            self.assertEqual(train.call_count, 2)
            self.assertEqual(len(results), 4)
            self.assertEqual(results["tiger/min1"]["queries"], 2)
            self.assertEqual(results["tiger/min2"]["queries"], 1)
            self.assertEqual(results["tiger/min1"]["checkpoint_sha256"],
                             results["tiger/min2"]["checkpoint_sha256"])
            folder = self.root / "runs/small/custom" / digest(ids)[:16] / "tiger"
            snapshot = folder / "min2/config.yaml"
            self.assertEqual(yaml.safe_load(snapshot.read_text(encoding="utf-8"))["min_history"], 2)
            replay = load_plan(parser().parse_args(["evaluate", "-c", str(snapshot)]))
            with patch("script.tasks.Task.rank", side_effect=AssertionError("unexpected inference")):
                self.assertEqual(experiment.run("evaluate", replay)["tiger"], results["tiger/min2"])
                predictions = experiment.run("predict", plan)
                self.assertEqual(set(predictions), {"tiger", "sasrec"})
                self.assertEqual(predictions["tiger"]["queries"], 2)
            self.assertEqual(train.call_count, 2)
            self.assertEqual(digest(data), original)
            self.assertEqual(Split.load(data, plan.sections["experiment"]).history(3), [3])
