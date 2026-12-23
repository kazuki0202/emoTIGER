"""Exercise the CLI without starting a training job or calling an API."""

import unittest

from main import parser, selection


class SelectionTest(unittest.TestCase):
    def select(self, *args):
        return selection(parser().parse_args(args))

    def test_existing_commands(self):
        self.assertEqual(self.select("run", "tiger"), ("qwen", "flant5xl"))
        self.assertEqual(self.select("ids", "openai"), ("qwen", "openai"))
        self.assertEqual(self.select("check", "--ids", "metadata-flant5xl"),
                         ("metadata", "flant5xl"))

    def test_models_are_independent(self):
        for command in ("run", "train", "predict", "evaluate", "check", "ids"):
            self.assertEqual(self.select(command, "--summary", "gemma", "--embedding", "openai"),
                             ("gemma", "openai"))
        self.assertEqual(self.select("ids", "--summary", "voxtral"), ("voxtral", "flant5xl"))

    def test_conflicting_options(self):
        with self.assertRaises(ValueError):
            self.select("run", "--summary", "gemma", "--ids", "metadata-openai")
        with self.assertRaises(ValueError):
            self.select("check", "--embedding", "openai", "--ids", "flant5xl")
