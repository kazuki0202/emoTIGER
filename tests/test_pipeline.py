"""Offline integration tests. No model downloads or external services."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from script.common import config, digest, records
from script.evaluation import query, score, score_by_history
from script.experiment import execute
from script.history import Split, prepare
from script.models import tiger
from script.models.p5 import P5Recommender, P5Tokens
from script.models.tiger import SemanticCatalog
from script.semantic_ids import assign, quantize
from script.tasks import Task


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "id_information.csv").write_text("id\nD\nC\nB\nA\n", encoding="utf-8")
        # Interleaved users, out-of-order rows, repeated plays, equal timestamps,
        # a 30-minute gap and sessions spanning each of the two UTC cutoffs.
        (self.root / "listening_history.csv").write_text(
            "user,song,timestamp\n"
            "old,B,2019-01-31 23:59\n"
            "new,C,2019-03-01 00:01\n"
            "old,A,2019-01-31 23:10\n"
            "old,A,2019-01-31 23:34\n"
            "old,C,2019-01-31 23:59\n"
            "old,D,2019-02-01 00:00\n"
            "old,B,2019-02-01 00:01\n"
            "old,B,2019-02-01 00:31\n"
            "old,A,2019-02-28 23:59\n"
            "old,B,2019-03-01 00:00\n"
            "old,C,2019-03-01 00:01\n"
            "old,D,2019-03-01 00:02\n"
            "new,D,2019-03-01 00:00\n"
            "new,B,2019-03-01 00:02\n"
            "other,D,2019-01-01 10:00\n"
            "other,C,2019-01-01 10:01\n"
            "other,B,2019-01-01 10:02\n", encoding="utf-8",
        )
        path = self.root / "split.npz"
        self.report = prepare(self.root, path)
        self.split = Split.load(path)
        ids = self.root / "ids.jsonl"
        ids.write_text("".join(json.dumps({"track_id": t, "codes": [i // 2, i % 2]}) + "\n"
                               for i, t in enumerate("ABCD")), encoding="utf-8")
        self.data = self.split, SemanticCatalog.load(ids), {"split": digest(path), "ids": digest(ids)}


class HistoryTest(Fixture):
    def test_boundaries_ties_and_repeats(self):
        s = self.split
        self.assertEqual(self.report["collapsed_events"], 16)
        self.assertEqual(s.targets("train", 5).tolist(), [1, 2, 14, 15])
        self.assertEqual(s.history(1), [1])
        self.assertEqual(s.history(2), [1])
        self.assertEqual(s.history(5), [])
        self.assertEqual(s.targets("validation").tolist(), [3, 4])
        self.assertEqual(s.history(3), [1, 2, 3])
        self.assertEqual(s.targets("test").tolist(), [7, 8, 9, 11, 12])
        self.assertEqual(s.history(7), [1])
        self.assertEqual(s.targets("test", 2).tolist(), [8, 9, 12])
        self.assertEqual(s.history(8), [1, 2])
        self.assertEqual(s.history(12), [4, 3])
        self.assertFalse(len(s.targets("test", 4)))
        s.settings["max_history"] = 2
        self.assertEqual(s.history(3), [2, 3])

    def test_every_observed_prefix(self):
        tracks = "ABCDEFG"
        (self.root / "id_information.csv").write_text("id\n" + "\n".join(tracks), encoding="utf-8")
        (self.root / "listening_history.csv").write_text(
            "user,song,timestamp\n" + "".join(
                f"u,{track},2019-0{month}-02 12:0{i}\n"
                for month in (1, 2, 3) for i, track in enumerate(tracks)
            ), encoding="utf-8",
        )
        path = self.root / "prefixes.npz"
        report = prepare(self.root, path)
        self.assertEqual(report["examples"], {"train": 6, "validation": 6, "test": 6})
        s = Split.load(path)
        for period in ("train", "validation", "test"):
            pairs = [("".join(tracks[i-1] for i in s.history(p)), tracks[s.item[p]-1])
                     for p in s.targets(period)]
            self.assertEqual(pairs, [(tracks[:i], tracks[i]) for i in range(1, 7)])
        s.settings["max_history"] = 2
        self.assertEqual([s.history(p) for p in s.targets("test", 5)], [[4, 5], [5, 6]])

    def test_metrics_and_query_alignment(self):
        s = self.split
        pos = s.targets("test")
        predictions = [{**query(s, p), "recommendations": ["B", "C"]} for p in pos]
        metrics = score(s, pos, predictions, [1, 2])
        self.assertEqual((metrics["users"], metrics["queries"]), (2, 5))
        self.assertEqual(metrics["Recall@1"], 2 / 5)
        self.assertEqual(metrics["Recall@2"], 4 / 5)
        self.assertAlmostEqual(metrics["NDCG@2"], (2 + 2 / math.log2(3)) / 5)
        self.assertEqual(metrics["user_groups"]["new"]["users"], 1)
        self.assertEqual(metrics["user_groups"]["new"]["queries"], 2)
        self.assertEqual(metrics["user_groups"]["existing"]["queries"], 3)
        with self.assertRaises(ValueError):
            score(s, pos, reversed(predictions), [1, 2])
        predictions[0]["recommendations"] = ["A", "A"]
        with self.assertRaises(ValueError):
            score(s, pos, predictions, [1, 2])

    def test_collision_ordinal(self):
        vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)
        opts = dict(codebook_size=2, levels=1, batch_size=4, epochs_per_level=1, seed=42)
        levels, codes = quantize(vectors, opts)
        np.testing.assert_array_equal(codes, quantize(vectors, opts, levels)[1])
        rows = list(assign("DCBA", codes))
        self.assertEqual([r["track_id"] for r in rows], list("ABCD"))
        self.assertEqual(len({tuple(r["codes"]) for r in rows}), 4)
        self.assertEqual([r["codes"][-1] for r in rows], [0, 1, 0, 1])

    def test_catalogue_coverage_uses_unique_top_k_tracks_and_history_subsets(self):
        positions = self.split.targets("test")
        rankings = [["A", "B"], ["B", "C"], ["A", "B"], ["C", "D"], ["C", "A"]]
        predictions = [{**query(self.split, position), "recommendations": ranking}
                       for position, ranking in zip(positions, rankings)]
        self.split.settings["max_history"] = 1
        results = score_by_history(self.split, positions, predictions, [1, 2], [1, 2, 3, 4])
        self.assertEqual(results[1]["CatalogCoverage@1"], 3 / 4)
        self.assertEqual(results[1]["CatalogCoverage@2"], 1)
        self.assertEqual(results[2]["CatalogCoverage@2"], 3 / 4)
        self.assertEqual(results[3]["CatalogCoverage@1"], 1 / 4)
        self.assertEqual(results[3]["CatalogCoverage@2"], 2 / 4)
        self.assertEqual(results[1]["user_groups"]["existing"]["CatalogCoverage@2"], 3 / 4)
        self.assertEqual(results[1]["user_groups"]["new"]["CatalogCoverage@2"], 3 / 4)
        self.assertIsNone(results[3]["user_groups"]["new"]["CatalogCoverage@2"])
        self.assertIsNone(results[4]["CatalogCoverage@2"])
        predictions[0]["recommendations"] = ["A", "A"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score_by_history(self.split, positions, predictions, [1, 2], [3])

    def test_catalogue_coverage_clips_top_k_to_catalogue_size(self):
        positions = self.split.targets("test")
        predictions = [{**query(self.split, position), "recommendations": list("ABCD")}
                       for position in positions]
        result = score(self.split, positions, predictions, [1, 10])
        self.assertEqual(result["CatalogCoverage@1"], 1 / 4)
        self.assertEqual(result["CatalogCoverage@10"], 1)


def tiny_p5(model_name, revision, item_count):
    from transformers import T5Config, T5ForConditionalGeneration

    cfg = T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=1,
                   num_decoder_layers=1, num_heads=2, decoder_start_token_id=0,
                   pad_token_id=0, eos_token_id=1)
    tokens = P5Tokens((12,), tuple(range(2, 12)), (13,), 1, 0, 0, 1, (14,), (15,), (16,))
    return P5Recommender(T5ForConditionalGeneration(cfg), tokens, item_count)


class TrainingTest(Fixture):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def exercise(self, method):
        cfg = {**config("experiment"), **config(method), "epochs": 1, "device": "cpu",
               "ks": [1, 2], "batch_size": 2, "beam_size": 4}
        folder = self.root / method
        result = execute("run", method, cfg, folder, self.data, minimum=2)
        self.assertEqual((result["users"], result["queries"]), (2, 3))
        before = digest(folder / "best.pt")
        predictions = folder / "predictions.jsonl"
        self.assertEqual([r["position"] for r in records(predictions)], [7, 8, 9, 11, 12])
        with patch.object(Task, "rank", side_effect=AssertionError("unexpected inference")):
            report = execute("evaluate", method, cfg, folder, self.data, minimum=3)
            all_rows = execute("evaluate", method, cfg, folder, self.data)
        self.assertEqual((report["users"], report["queries"]), (1, 1))
        self.assertEqual(report["checkpoint_sha256"], before)
        self.assertEqual(all_rows["queries"], 5)
        self.assertEqual(list(folder.rglob("predictions.jsonl")), [predictions])
        self.assertEqual(json.loads((folder / "predictions.json").read_text())["settings"]["min_history"], 1)
        rows = list(records(predictions))
        saved = json.loads((folder / "min2" / "evaluation.json").read_text(encoding="utf-8"))
        for cutoff in cfg["ks"]:
            covered = {track for row in rows if row["history_length"] >= 2
                       for track in row["recommendations"][:cutoff]}
            self.assertEqual(result[f"CatalogCoverage@{cutoff}"], len(covered) / len(self.split.tracks))
            self.assertEqual(saved[f"CatalogCoverage@{cutoff}"], result[f"CatalogCoverage@{cutoff}"])
            self.assertIn(f"CatalogCoverage@{cutoff}", all_rows)
        self.assertEqual(execute("train", method, cfg, folder, self.data)["epochs"], 1)
        first = json.loads((folder / "training.json").read_text())["history"]
        cfg["epochs"] = 2
        self.assertEqual(execute("train", method, cfg, folder, self.data)["epochs"], 2)
        summary = json.loads((folder / "training.json").read_text())
        history = summary["history"]
        self.assertEqual([row["epoch"] for row in history], [1, 2])
        self.assertEqual(history[:1], first)
        self.assertTrue(all(math.isfinite(row["train_loss"]) for row in history))
        self.assertEqual(history[-1]["validation_loss"], summary["validation_loss"])
        self.assertEqual(min(row["validation_loss"] for row in history), summary["best_loss"])
        with self.assertRaisesRegex(ValueError, "Different split"):
            execute("train", method, {**cfg, "seed": 100}, folder, self.data)

    def test_tiger(self):
        self.exercise("tiger")

    def test_tiger_vectorized_batches(self):
        self.split.settings["max_history"] = 2
        cfg = {**config("experiment"), **config("tiger"), "max_history": 2}
        task = Task("tiger", cfg, self.split, self.data[1], torch.device("cpu"))
        task.prepare_training()
        task.model.eval()
        for positions in (task.train, task.validation, self.split.targets("test")):
            examples = [(task.catalog.encode_history(
                [task.tracks[i - 1] for i in self.split.history(p)], cfg["max_history"]),
                task.catalog.encode_track(task.tracks[self.split.item[p] - 1])) for p in positions]
            source, decoder, labels = tiger.collate(examples)
            self.assertTrue(torch.equal(task.tiger_source(positions), source))
            with torch.no_grad():
                logits = task.model(source, decoder)
                expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
                loss, _ = task.loss(positions, False, None, None)
            torch.testing.assert_close(loss, expected)

    @torch.inference_mode()
    def test_tiger_batched_beam_matches_scalar_including_ties(self):
        # Uneven branching, unsorted codes and mixed input lengths exercise
        # padding, repeated beam parents and the catalogue's stable tie order.
        codes = {"A": (1, 2, 0), "B": (0, 1, 0), "C": (1, 2, 1), "D": (1, 0, 0)}
        catalog = SemanticCatalog(codes, {v: k for k, v in codes.items()}, (2, 3, 2))
        cfg = {**config("experiment"), **config("tiger"), "max_history": 2,
               "architecture": dict(d_model=16, nhead=2, num_encoder_layers=1,
                                    num_decoder_layers=2, dim_feedforward=32, dropout=0.1)}
        torch.manual_seed(13)
        task = Task("tiger", cfg, self.split, catalog, torch.device("cpu"))
        task.model.eval()
        trie = tiger.catalogue_trie(catalog)
        search = tiger.BeamSearch(catalog, task.device)
        positions = self.split.targets("test")
        source = task.tiger_source(positions)
        for ties in (False, True):
            if ties:
                task.model.embedding.weight.zero_()
            for width in (1, 2, 3, 8):
                old = []
                for p in positions:
                    tracks = [task.tracks[i - 1] for i in self.split.history(p)]
                    ranked = tiger.constrained_beam(task.model, catalog, trie, tracks,
                                                    max_history=2, beam_size=width, device=task.device)
                    old.append([track for track, _ in ranked])
                with self.subTest(width=width, ties=ties):
                    self.assertEqual(search.rank(task.model, source, width, width), old)

    def test_legacy_checkpoint_cannot_resume_or_predict(self):
        cfg = {**config("experiment"), **config("tiger"), "epochs": 1, "device": "cpu"}
        folder = self.root / "tiger"
        execute("train", "tiger", cfg, folder, self.data)
        for name in ("best.pt", "last.pt"):
            state = torch.load(folder / name, map_location="cpu", weights_only=True)
            del state["identity"]["validation_targets"]
            torch.save(state, folder / name)
        for command in ("train", "predict", "evaluate"):
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, "validation targets"):
                execute(command, "tiger", cfg, folder, self.data)
        self.assertFalse((folder / "predictions.jsonl").exists())

    def test_tiger_nonfinite_loss_preserves_last_good_epoch(self):
        folder = self.root / "tiger"
        cfg = {**config("experiment"), **config("tiger"), "epochs": 1, "device": "cpu"}
        execute("train", "tiger", cfg, folder, self.data)
        before = {p: digest(folder / p) for p in ("best.pt", "last.pt", "training.json")}
        cfg["epochs"] = 2
        original = Task.loss
        for stage in ("training", "validation"):
            def bad_loss(task, batch, training, rng, hidden):
                if training == (stage == "training"):
                    return torch.tensor(float("nan")), None
                return original(task, batch, training, rng, hidden)

            with self.subTest(stage=stage), patch.object(Task, "loss", bad_loss):
                error = f"Non-finite {stage} loss .*epoch=2, batch=1, lr=0.001"
                with self.assertRaisesRegex(FloatingPointError, error):
                    execute("train", "tiger", cfg, folder, self.data)
                self.assertEqual({p: digest(folder / p) for p in before}, before)

    def test_tiger_nonfinite_gradient_stops_before_update(self):
        folder = self.root / "tiger"
        cfg = {**config("experiment"), **config("tiger"), "epochs": 1, "device": "cpu"}
        with (patch("script.training.clip_grad_norm_", return_value=torch.tensor(float("inf"))),
              patch.object(torch.optim.AdamW, "step") as step):
            with self.assertRaisesRegex(FloatingPointError, "Non-finite gradient norm .*epoch=1, batch=1"):
                execute("train", "tiger", cfg, folder, self.data)
            step.assert_not_called()
        self.assertFalse((folder / "last.pt").exists())
        self.assertFalse((folder / "best.pt").exists())

    def test_sasrec(self):
        self.exercise("sasrec")

    def test_gru4rec(self):
        self.exercise("gru4rec")

    @patch.object(P5Recommender, "from_pretrained", side_effect=tiny_p5)
    def test_p5(self, factory):
        self.exercise("p5")
        factory.assert_called_once()
