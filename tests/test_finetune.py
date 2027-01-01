"""Exercise full Qwen3 fine-tuning with a tiny, local, offline checkpoint."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

import finetune
import main
from script.common import records
from script.finetune.qwen3 import NextTrack, pretrained
from script.history import Split, prepare
from script.models.tiger import SemanticCatalog


class FineTuneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True,
            bos_token_id=1, eos_token_id=2,
        ))
        self.base = self.root / "base"
        model.save_pretrained(self.base)
        self.initial = model.state_dict()
        (self.root / "id_information.csv").write_text("id\nA\nB\nC\nD\n", encoding="utf-8")
        (self.root / "listening_history.csv").write_text(
            "user,song,timestamp\n" + "".join(
                f"u,{item},2019-0{month}-01 00:0{i}\n"
                for month in (1, 2, 3) for i, item in enumerate("ABCD")
            ) + "new,B,2019-03-02 00:00\nnew,A,2019-03-02 00:01\n", encoding="utf-8")
        self.archive = self.root / "split.npz"
        prepare(self.root, self.archive)
        self.ids = self.root / "ids.jsonl"
        self.ids.write_text("".join(json.dumps({"track_id": t, "codes": [0, i // 2, i % 2]}) + "\n"
                                    for i, t in enumerate("ABCD")), encoding="utf-8")
        self.path = self.root / "tiny.yaml"
        self.cfg = {"semantic_ids": str(self.ids), "min_history": [1, 3],
                    "experiment": {"epochs": 1, "max_history": 2, "device": "cpu", "ks": [1, 3]},
                    "qwen3": {"model": str(self.base), "batch_size": 2, "beam_size": 4,
                              "gradient_accumulation_steps": 2, "learning_rate": 0.001}}

    def invoke(self, command, *args):
        self.path.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        parsed = finetune.parser().parse_args([command, "-c", str(self.path), *args])
        with (patch("script.settings.SPLIT", self.archive), patch("script.experiment.RAW", self.root),
              patch.object(finetune, "OUTPUT", self.root)):
            return finetune.run(parsed)

    def test_default_inputs_match_tiger(self):
        snapshot, split, ids = finetune.settings(finetune.parser().parse_args(["check"]))
        tiger = main.load_plan(main.parser().parse_args(["check", "tiger"]))
        self.assertEqual((split, ids), (tiger.split_path, tiger.id_file))
        for key in ("max_history", "ks", "session_minutes", "validation_start", "test_start"):
            self.assertEqual(snapshot["experiment"][key], tiger.sections["experiment"][key])
        self.assertEqual(snapshot["qwen3"]["model"], "Qwen/Qwen3-1.7B")
        self.assertEqual(main.load_plan(main.parser().parse_args(["run", "all"])).methods,
                         ["tiger", "sasrec", "gru4rec", "p5"])

    def test_causal_targets_and_catalogue_beam(self):
        split = Split.load(self.archive)
        catalog = SemanticCatalog.load(self.ids)
        model = pretrained({**self.cfg["qwen3"], "revision": "main"}, catalog)
        task = NextTrack(model, split, catalog)
        inputs, mask, targets = task.batch([1, 2])
        self.assertEqual(inputs[0][mask[0]].tolist(), task.tokens[1] + [33] + task.tokens[2][:-1])
        self.assertEqual(targets.tolist(), [task.tokens[2], task.tokens[3]])
        self.assertAlmostEqual(task.loss([1, 2]).item(),
                               (task.loss([1]).item() + task.loss([2]).item()) / 2, places=5)
        # With no pruning the beam must agree with exhaustive teacher-forced scores.
        expected = []
        for track in "ABCD":
            original = split.item[1]
            split.item[1] = "ABCD".index(track) + 1
            expected.append((task.loss([1]).item(), track))
            split.item[1] = original
        rankings = list(task.rank([1, 2, 3], 4, 4, batch_size=3))
        self.assertEqual(rankings[0], [t for _, t in sorted(expected)])
        self.assertEqual(rankings, list(task.rank([1, 2, 3], 4, 4)))

    def test_offline_full_training_and_cache(self):
        report = self.invoke("check")
        folder = Path(report["output"])
        seen = {True: [], False: []}
        original = NextTrack.loss

        def capture(task, positions):
            seen[task.model.training].extend(positions)
            return original(task, positions)

        with patch.object(NextTrack, "loss", capture):
            scores = self.invoke("run")
        self.assertEqual(sorted(seen[True]), [1, 2, 3])
        self.assertEqual(seen[False], [5, 6, 7])
        saved = torch.load(folder / "best.pt", weights_only=True)
        for layer in range(2):
            key = f"model.layers.{layer}.self_attn.q_proj.weight"
            self.assertFalse(torch.equal(self.initial[key], saved["model"][key]))
        self.assertEqual(scores[1]["queries"], 4)
        self.assertEqual(scores[1]["user_groups"]["new"]["queries"], 1)
        self.assertEqual(scores[3]["queries"], 1)
        rows = list(records(folder / "predictions.jsonl"))
        self.assertEqual([r["position"] for r in rows], [9, 10, 11, 13])
        for minimum in (1, 3):
            for cutoff in (1, 3):
                covered = {track for row in rows if row["history_length"] >= minimum
                           for track in row["recommendations"][:cutoff]}
                self.assertEqual(scores[minimum][f"CatalogCoverage@{cutoff}"], len(covered) / 4)
        self.cfg["qwen3"]["prediction_batch_size"] = 1
        with patch("script.finetune.pipeline.restore", side_effect=AssertionError("cache miss")):
            self.assertEqual(self.invoke("evaluate", "--min-history", "2")[2]["queries"], 2)
            self.assertEqual(self.invoke("predict")["queries"], 4)
        self.cfg["experiment"]["epochs"] = 2
        with patch("script.finetune.pipeline.pretrained", side_effect=AssertionError("download")):
            self.assertEqual(self.invoke("train")["epochs"], 2)
        history = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        self.assertEqual(history["best_loss"], min(r["validation_loss"] for r in history["history"]))
        self.cfg["experiment"]["epochs"] = 1
        with self.assertRaisesRegex(ValueError, "epoch count"):
            self.invoke("train")
        self.cfg["experiment"]["seed"] = 9
        with self.assertRaisesRegex(ValueError, "Different split"):
            self.invoke("predict")

    def test_adafactor_and_invalid_config(self):
        self.cfg["qwen3"]["optimizer"] = "adafactor"
        self.assertEqual(self.invoke("train")["epochs"], 1)
        for bad in ({"beam_size": 2}, {"gradient_accumulation_steps": 0}, {"lora": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.cfg["qwen3"].update(bad)
                self.invoke("check")
            self.cfg["qwen3"].pop(next(iter(bad)))
