"""Check that both embedding paths can restart without contacting a service."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from script.embeddings import ensure_embeddings, load_embeddings
from script.metadata import descriptions
from script.openai_embeddings import OpenAITextEmbedder


class CatalogueTest(unittest.TestCase):
    def test_cache(self):
        texts = {track: {"track_id": track, "context_text": track,
                         "context_sha256": hashlib.sha256(track.encode()).hexdigest()}
                 for track in ("A", "B", "C")}
        for backend, encoder in (("flant5xl", "FlanEncoder"), ("openai", "OpenAITextEmbedder")):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                with patch("script.embeddings." + encoder) as factory:
                    model = factory.return_value
                    model.dimension = 3
                    model.encode.return_value = np.eye(3, dtype=np.float32)
                    ensure_embeddings(path, backend, texts)
                    ensure_embeddings(path, backend, texts)
                    factory.assert_called_once()
                    model.encode.assert_called_once_with(["A", "B", "C"])
                    tracks, matrix, _ = load_embeddings(path)
                    self.assertEqual(tracks, list(texts))
                    np.testing.assert_array_equal(matrix, np.eye(3))
                    changed = {**texts, "B": {**texts["B"], "context_sha256": "changed"}}
                    with self.assertRaisesRegex(ValueError, "differs"):
                        ensure_embeddings(path, backend, changed)

    def test_missing_api_key(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                OpenAITextEmbedder(model_id="text-embedding-3-small")

    def test_metadata_keeps_missing_tracks(self):
        files = {"id_information.csv": "id\tartist\tsong\nA\tArtist A\tSong A\n",
                 "id_genres.csv": "id\tgenres\nA\tRock,rock\n",
                 "id_metadata.csv": "id\trelease\nA\t1988-01-01\n",
                 "id_lang.csv": "id\tlang\nA\tEN\n"}
        with tempfile.TemporaryDirectory() as tmp:
            for filename, content in files.items():
                (Path(tmp) / filename).write_text(content, encoding="utf-8")
            a, b = descriptions(Path(tmp), ["A", "B"])
            self.assertIn("1980s", a["context_text"])
            self.assertIn("Genres: rock\n", a["context_text"])
            self.assertEqual(b["track_id"], "B")
            self.assertEqual(b["context_text"].count("unknown"), 5)
