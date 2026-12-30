"""OpenAI embeddings for the same track contexts used by the local encoder."""

from __future__ import annotations

import os
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

DIMENSIONS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}
MAX_INPUT_TOKENS = 8192
MAX_REQUEST_TOKENS = 300_000
MAX_REQUEST_INPUTS = 2048


def openai_batches(
    records: Iterable[dict[str, Any]], batch_size: int, max_input_tokens: int
) -> Iterator[list[dict[str, Any]]]:
    """Keep each checkpointable batch within both API request limits."""
    batch = []
    budget = 0
    for record in records:
        text = record.get("context_text")
        # Byte-pair encoding uses at most one token per UTF-8 byte. Invalid
        # contexts are handled by the shared validation before encoding.
        size = min(len(text.encode("utf-8")), max_input_tokens) if isinstance(text, str) else 0
        if batch and budget + size > MAX_REQUEST_TOKENS:
            yield batch
            batch, budget = [], 0
        batch.append(record)
        budget += size
        if len(batch) == min(batch_size, MAX_REQUEST_INPUTS):
            yield batch
            batch, budget = [], 0
    if batch:
        yield batch


class OpenAITextEmbedder:
    def __init__(
        self,
        *,
        model_id: str,
        max_input_tokens: int = MAX_INPUT_TOKENS,
        normalize: bool = True,
    ) -> None:
        if model_id not in DIMENSIONS:
            raise ValueError(f"Unsupported OpenAI embedding model {model_id!r}. Choose from {list(DIMENSIONS)}")
        if not 1 <= max_input_tokens <= MAX_INPUT_TOKENS:
            raise ValueError(f"OpenAI max_input_tokens must be between 1 and {MAX_INPUT_TOKENS}")
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("Set OPENAI_API_KEY in the process environment or the project-root .env file")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError('Install OpenAI dependencies with pip install -r requirements.txt') from exc

        self.model_id = model_id
        self.dimension = DIMENSIONS[model_id]
        self.max_input_tokens = max_input_tokens
        self.normalize = normalize
        self.prompt_tokens = 0
        # Do not route the API key through a local OpenAI-compatible summary server.
        self.client = OpenAI(api_key=key, base_url="https://api.openai.com/v1")

    def _inputs(self, texts: Sequence[str]) -> list[str] | list[list[int]]:
        if all(len(text.encode("utf-8")) <= self.max_input_tokens for text in texts):
            return list(texts)
        try:
            import tiktoken
        except ImportError as exc:
            raise RuntimeError('Install tiktoken with pip install -r requirements.txt') from exc
        encoding = tiktoken.encoding_for_model(self.model_id)
        # A request must contain either strings or token arrays, never a mix.
        return [encoding.encode_ordinary(text)[:self.max_input_tokens] for text in texts]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        inputs = self._inputs(texts)
        try:
            response = self.client.embeddings.create(
                model=self.model_id, input=inputs, encoding_format="float"
            )
        except Exception as exc:
            # SDK error bodies can echo credentials or request content.
            status = getattr(exc, "status_code", None)
            detail = f"HTTP {status}" if status else type(exc).__name__
            raise RuntimeError(f"OpenAI embeddings request failed ({detail})") from None

        rows = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in rows] != list(range(len(texts))):
            raise RuntimeError("OpenAI returned missing, duplicate or invalid embedding indices")
        matrix = np.asarray([item.embedding for item in rows], dtype=np.float32)
        if matrix.shape != (len(texts), self.dimension):
            raise RuntimeError(f"Unexpected OpenAI embedding shape {matrix.shape} for {self.model_id}")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise RuntimeError("OpenAI returned a non-finite or zero embedding")
        if self.normalize:
            matrix /= norms
        self.prompt_tokens += response.usage.prompt_tokens
        return matrix

    def close(self) -> None:
        self.client.close()
