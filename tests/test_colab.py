"""Verify Colab execution mode speedups, equivalence and checkpoint compatibility."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import T5Config, T5ForConditionalGeneration

from main import load_plan, parser
from script import experiment
from script.common import config, digest
from script.experiment import colab_runtime, execute
from script.history import Split, prepare
from script.models.p5 import P5Recommender, P5Tokens
from script.models.tiger import SemanticCatalog
from script.tasks import Task


def make_tiny_p5(item_count: int, separator: tuple[int, ...] = (13,)) -> P5Recommender:
    torch.manual_seed(7)
    cfg = T5Config(
        vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=2,
        num_decoder_layers=2, num_heads=2, decoder_start_token_id=0,
        pad_token_id=0, eos_token_id=1, dropout_rate=0.0,
    )
    width = len(str(item_count - 1)) if item_count > 1 else 0
    tokens = P5Tokens(
        prompt=(12, 17), digits=tuple(range(2, 12)), separator=separator,
        width=width, pad=0, start=0, eos=1,
        choose_prompt=(14,), verify_prompt=(15,), candidates=(16,),
    )
    model = P5Recommender(T5ForConditionalGeneration(cfg), tokens, item_count)
    model.eval()
    return model


class ColabModeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "id_information.csv").write_text("id\nD\nC\nB\nA\n", encoding="utf-8")
        (self.root / "listening_history.csv").write_text(
            "user,song,timestamp\n"
            "old,A,2019-01-31 23:10\n"
            "old,B,2019-01-31 23:20\n"
            "old,C,2019-01-31 23:30\n"
            "old,D,2019-02-01 00:00\n"
            "old,B,2019-02-01 00:05\n"
            "old,A,2019-02-28 23:59\n"
            "old,B,2019-03-01 00:00\n"
            "old,C,2019-03-01 00:01\n"
            "new,D,2019-03-01 00:00\n"
            "new,A,2019-03-01 00:02\n",
            encoding="utf-8",
        )
        split_path = self.root / "split.npz"
        prepare(self.root, split_path)
        self.split = Split.load(split_path)
        ids_path = self.root / "ids.jsonl"
        ids_path.write_text(
            "".join(json.dumps({"track_id": t, "codes": [i // 2, i % 2]}) + "\n"
                    for i, t in enumerate("ABCD")),
            encoding="utf-8",
        )
        self.catalog = SemanticCatalog.load(ids_path)
        self.inputs = {"split_sha256": digest(split_path), "semantic_ids_sha256": digest(ids_path)}
        self.data = (self.split, self.catalog, self.inputs)
        self.split_path = split_path
        self.ids_path = ids_path

    def test_cli_and_yaml_colab_options(self):
        default_plan = load_plan(parser().parse_args(["run"]))
        self.assertFalse(default_plan.colab)
        for cmd in ("run", "train", "predict", "evaluate", "check"):
            plan = load_plan(parser().parse_args([cmd, "tiger", "--colab"]))
            self.assertTrue(plan.colab, cmd)

        cfg_file = self.root / "colab_cfg.yaml"
        cfg_file.write_text("colab: true\nmodels: [tiger]\n", encoding="utf-8")
        yaml_plan = load_plan(parser().parse_args(["check", "-c", str(cfg_file)]))
        self.assertTrue(yaml_plan.colab)

        bad_file = self.root / "bad_colab.yaml"
        bad_file.write_text("colab: invalid\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "colab"):
            load_plan(parser().parse_args(["check", "-c", str(bad_file)]))

        with (patch("script.settings.SPLIT", self.split_path),
              patch.object(experiment, "RAW", self.root),
              patch.object(experiment, "RECOMMENDATIONS", self.root / "out")):
            cfg_file.write_text(f"semantic_ids: {self.ids_path.name}\nmodels: [tiger]\n", encoding="utf-8")
            off_plan = load_plan(parser().parse_args(["check", "-c", str(cfg_file)]))
            on_plan = load_plan(parser().parse_args(["check", "-c", str(cfg_file), "--colab"]))
            self.assertNotIn("colab", experiment.run("check", off_plan))
            self.assertIs(experiment.run("check", on_plan).get("colab"), True)

    def test_colab_runtime_restores_backend_flags(self):
        orig_matmul = torch.get_float32_matmul_precision()
        orig_tf32 = torch.backends.cudnn.allow_tf32
        orig_bench = torch.backends.cudnn.benchmark
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        try:
            with colab_runtime(False, torch.device("cuda")):
                self.assertEqual(torch.get_float32_matmul_precision(), "highest")
                self.assertFalse(torch.backends.cudnn.allow_tf32)
                self.assertFalse(torch.backends.cudnn.benchmark)

            with self.assertRaises(RuntimeError):
                with colab_runtime(True, torch.device("cuda")):
                    self.assertEqual(torch.get_float32_matmul_precision(), "high")
                    self.assertTrue(torch.backends.cudnn.allow_tf32)
                    self.assertTrue(torch.backends.cudnn.benchmark)
                    raise RuntimeError("boom")

            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertFalse(torch.backends.cudnn.benchmark)
        finally:
            torch.set_float32_matmul_precision(orig_matmul)
            torch.backends.cudnn.allow_tf32 = orig_tf32
            torch.backends.cudnn.benchmark = orig_bench

    def test_p5_fast_table_matches_standard_collate_and_rng_state(self):
        for item_count, sep in ((1, (13,)), (4, (13,)), (105, (13, 18))):
            model = make_tiny_p5(item_count, separator=sep)
            fast = model.tokens.fast_table(item_count)
            pool = sorted({1, min(2, item_count), max(1, item_count // 2), item_count})
            rng_histories = random.Random(99)
            for step in range(10):
                histories = [
                    [rng_histories.choice(pool) for _ in range(rng_histories.randint(1, 6))]
                    for _ in range(7)
                ]
                targets = [rng_histories.choice(pool) for _ in range(7)]

                (src_ref,) = model.tokens.collate(histories)
                (src_fast,) = fast.collate(histories)
                self.assertTrue(torch.equal(src_ref, src_fast))

                val_ref = model.tokens.collate(histories, targets)
                val_fast = fast.collate(histories, targets)
                self.assertTrue(torch.equal(val_ref[0], val_fast[0]))
                self.assertTrue(torch.equal(val_ref[1], val_fast[1]))

                rng1 = random.Random(1000 + step)
                rng2 = random.Random(1000 + step)
                tr_ref = model.tokens.collate(histories, targets, train_pool=pool, rng=rng1)
                tr_fast = fast.collate(histories, targets, train_pool=pool, rng=rng2)
                self.assertTrue(torch.equal(tr_ref[0], tr_fast[0]))
                self.assertTrue(torch.equal(tr_ref[1], tr_fast[1]))
                self.assertEqual(rng1.getstate(), rng2.getstate())

        model = make_tiny_p5(10)
        fast = model.tokens.fast_table(10)
        with self.assertRaisesRegex(ValueError, "missing from the train pool"):
            fast.collate([[1, 2]], [5], train_pool=[1, 2, 3], rng=random.Random(1))

    @torch.inference_mode()
    def test_p5_rank_batched_matches_scalar_rank(self):
        for item_count in (1, 4, 15, 105):
            model = make_tiny_p5(item_count)
            fast = model.tokens.fast_table(item_count)
            rng = random.Random(item_count + 7)
            histories = [
                [rng.randint(1, item_count) for _ in range(rng.randint(1, 5))]
                for _ in range(6)
            ]
            (source,) = fast.collate(histories)
            for beam_size in (1, 3, 12):
                for top_k in (1, 3, 8):
                    with self.subTest(item_count=item_count, beam_size=beam_size, top_k=top_k):
                        expected = model.rank(source, top_k, beam_size)
                        actual = model.rank_batched(source, top_k, beam_size)
                        self.assertEqual(len(actual), len(expected))
                        for row_act, row_exp in zip(actual, expected):
                            self.assertEqual([i for i, _ in row_act], [i for i, _ in row_exp])
                            torch.testing.assert_close(
                                torch.tensor([s for _, s in row_act]),
                                torch.tensor([s for _, s in row_exp]),
                                rtol=1e-4, atol=1e-5,
                            )
        self.assertEqual(make_tiny_p5(4).rank_batched(torch.empty((0, 3), dtype=torch.long), 2, 4), [])

    @patch.object(P5Recommender, "from_pretrained",
                  side_effect=lambda name, rev, count: make_tiny_p5(count))
    def test_colab_and_standard_checkpoints_are_interchangeable(self, _mock_p5):
        for method in ("tiger", "p5"):
            with self.subTest(method=method):
                cfg = {**config("experiment"), **config(method), "epochs": 1, "device": "cpu",
                       "ks": [1, 2], "batch_size": 2, "beam_size": 4}
                colab_dir = self.root / f"{method}_colab"
                std_dir = self.root / f"{method}_std"

                res_colab = execute("run", method, cfg, colab_dir, self.data, minimum=1, colab=True)
                res_std = execute("run", method, cfg, std_dir, self.data, minimum=1, colab=False)
                self.assertEqual(res_colab["queries"], res_std["queries"])
                self.assertAlmostEqual(res_colab["Recall@2"], res_std["Recall@2"])
                self.assertAlmostEqual(res_colab["NDCG@2"], res_std["NDCG@2"])

                # Standard mode can evaluate predictions created in Colab mode without re-predicting.
                with patch.object(Task, "rank", side_effect=AssertionError("unexpected inference")):
                    reused = execute("evaluate", method, cfg, colab_dir, self.data, minimum=1, colab=False)
                self.assertEqual(reused, res_colab)

                # Standard mode can resume epoch 2 from a Colab-trained checkpoint.
                cfg2 = {**cfg, "epochs": 2}
                resumed = execute("train", method, cfg2, colab_dir, self.data, colab=False)
                self.assertEqual(resumed["epochs"], 2)


if __name__ == "__main__":
    unittest.main()
