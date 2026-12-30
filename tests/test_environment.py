"""Test environment loading using dummy settings, without opening real .env files."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from script.common import ROOT, load_environment


class EnvironmentTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "dummy-settings.txt"

    def test_loads_quoted_values_and_windows_bom(self):
        self.path.write_text('OPENAI_API_KEY="dummy-local-key"\nEMOTIGER_TEST_VALUE=hello\n',
                             encoding="utf-8-sig")
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(load_environment(self.path))
            self.assertEqual(os.environ["OPENAI_API_KEY"], "dummy-local-key")
            self.assertEqual(os.environ["EMOTIGER_TEST_VALUE"], "hello")

    def test_existing_process_environment_takes_priority(self):
        self.path.write_text("OPENAI_API_KEY=dummy-local-key\n", encoding="utf-8")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "dummy-process-key"}, clear=True):
            load_environment(self.path)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "dummy-process-key")

    def test_missing_settings_are_optional(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(load_environment(self.path))
            self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_default_path_is_explicitly_project_root(self):
        with patch("dotenv.load_dotenv", return_value=False) as loader:
            load_environment()
        loader.assert_called_once_with(dotenv_path=ROOT / ".env", override=False,
                                       encoding="utf-8-sig")

    def test_cli_loads_settings_before_building_embeddings_without_printing_key(self):
        self.path.write_text("OPENAI_API_KEY=dummy-local-key\n", encoding="utf-8")

        def build(plan):
            self.assertEqual(os.environ["OPENAI_API_KEY"], "dummy-local-key")
            return {"status": "ok"}

        output = io.StringIO()
        with (patch.dict(os.environ, {}, clear=True),
              patch("sys.argv", ["main.py", "ids", "--summary", "gemma", "--embedding", "openai"]),
              patch("main.load_environment", side_effect=lambda: load_environment(self.path)),
              patch("main.load_plan"),
              patch("script.semantic_ids.build_ids", side_effect=build),
              contextlib.redirect_stdout(output)):
            main.main()
        self.assertIn('"status": "ok"', output.getvalue())
        self.assertNotIn("dummy-local-key", output.getvalue())


if __name__ == "__main__":
    unittest.main()
