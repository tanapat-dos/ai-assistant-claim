from __future__ import annotations

import time
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...


class MultilingualEmbedder:
    """Lazy local embedding model shared by classification and retrieval."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
    ) -> None:
        self.model_name = model_name
        self._model = None
        self.load_duration_ms: float | None = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            started = time.perf_counter()
            self._model = SentenceTransformer(self.model_name)
            self.load_duration_ms = (time.perf_counter() - started) * 1000.0
        return self._model

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        prepared = [f"{prefix}: {text}" for text in texts]
        return np.asarray(
            self.model.encode(
                prepared,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "query")

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "passage")
