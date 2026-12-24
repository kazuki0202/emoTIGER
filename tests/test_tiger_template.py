"""Guard the TIGER reference and the Qwen + OpenAI comparison."""

import io
import random
import unittest
from unittest.mock import patch

import torch

from main import load_plan, main, parser
from script.settings import read_config
from script.tasks import buffered_order
from script.training import training_dtype


class TigerTemplateTest(unittest.TestCase):
    def test_reference_matches_the_recorded_training_settings(self):
        plan = load_plan(parser().parse_args(["check", "-c", "tiger_template"]))
        self.assertEqual(plan.methods, ["tiger"])
        self.assertEqual((plan.source, plan.backend, plan.minimums), ("qwen", "flant5xl", [1]))
        cfg = plan.model_config("tiger")
        expected = {
            "batch_size": 256, "epochs": 200, "patience": 5, "learning_rate": 0.001,
            "max_examples": None, "max_history": 20, "seed": 42, "shuffle_buffer": 10000,
            "weight_decay": 0.01, "clip_grad_norm": 1.0, "session_minutes": 30,
            "beam_size": 50, "ks": [5, 10, 20],
            "architecture": {"d_model": 128, "nhead": 4, "num_encoder_layers": 4,
                             "num_decoder_layers": 4, "dim_feedforward": 1024, "dropout": 0.1},
        }
        for key, value in expected.items():
            self.assertEqual(cfg[key], value, key)
        _, template = read_config("tiger_template")
        self.assertEqual({**template["experiment"], **template["tiger"]}, cfg)

    def test_history10_uses_the_selected_catalogue_and_safe_training_settings(self):
        plan = load_plan(parser().parse_args(["check", "-c", "history10"]))
        self.assertEqual(plan.methods, ["tiger", "sasrec", "p5", "gru4rec"])
        self.assertEqual((plan.source, plan.backend, plan.minimums), ("qwen", "openai", [1, 5, 10]))
        cfg = plan.model_config("tiger")
        self.assertEqual((cfg["max_history"], cfg["epochs"]), (20, 50))
        self.assertEqual((cfg["learning_rate"], cfg["precision"]), (0.001, "fp32"))

    def test_numerical_failure_is_not_reported_as_a_usage_error(self):
        message = "Non-finite validation loss (tiger, epoch=1, batch=2)"
        with (patch("sys.argv", ["main.py", "train", "tiger"]),
              patch("script.experiment.run", side_effect=FloatingPointError(message)),
              patch("sys.stderr", new_callable=io.StringIO) as stderr,
              self.assertRaises(SystemExit) as error):
            main()
        self.assertEqual(error.exception.code, 1)
        self.assertIn(message, stderr.getvalue())
        self.assertNotIn("usage:", stderr.getvalue())

    def test_precision_selection(self):
        cuda = torch.device("cuda")
        with patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(training_dtype("tiger", {"precision": "auto"}, cuda), torch.float32)
            with self.assertRaisesRegex(ValueError, "does not support bf16"):
                training_dtype("tiger", {"precision": "bf16"}, cuda)
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(training_dtype("tiger", {"precision": "auto"}, cuda), torch.bfloat16)
            self.assertEqual(training_dtype("tiger", {"precision": "fp32"}, cuda), torch.float32)
            self.assertEqual(training_dtype("tiger", {"precision": "fp16"}, cuda), torch.float16)

    def test_buffer_preserves_training_targets(self):
        positions = list(range(40))
        for size in (0, 1, 5, 10000):
            with self.subTest(size=size):
                order = list(buffered_order(positions, size, random.Random(42)))
                self.assertEqual(sorted(order), positions)
                self.assertEqual(order, list(buffered_order(positions, size, random.Random(42))))
                if size <= 1:
                    self.assertEqual(order, positions)
                else:
                    self.assertNotEqual(order, positions)
