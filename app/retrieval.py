"""Guidance retrieval with multilingual E5 embeddings and Chroma cosine search."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Sequence
from uuid import uuid4

import chromadb
import numpy as np
from chromadb.api import ClientAPI
from chromadb.config import Settings

from app.models import (
    GuidanceMatch,
    GuidanceSnippet,
    GuidanceStepReport,
    NearDuplicatePair,
)
from app.nlp import Embedder
from app.thresholds import (
    GUIDANCE_TOP_K,
    MAX_CACHED_INDEXES,
    NEAR_DUPLICATE_SIMILARITY,
)


_shared_client: ClientAPI | None = None
_shared_client_lock = threading.Lock()


def _get_shared_client() -> ClientAPI:
    global _shared_client
    if _shared_client is None:
        with _shared_client_lock:
            if _shared_client is None:
                _shared_client = chromadb.Client(
                    Settings(anonymized_telemetry=False, is_persistent=False)
                )
    return _shared_client


def _l2_normalise(embeddings: np.ndarray) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("The Embedder must return one row per passage.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return np.asarray(matrix / norms, dtype=np.float32)


class GuidanceIndex:
    """An isolated in-memory Chroma cosine collection for one Knowledge Base."""

    def __init__(
        self,
        guidance: list[GuidanceSnippet],
        embedder: Embedder,
        content_hash: str | None = None,
    ) -> None:
        if not guidance:
            raise ValueError("At least one guidance snippet is required.")
        self.guidance = list(guidance)
        self.embedder = embedder
        self.content_hash = content_hash
        self.last_step_report: GuidanceStepReport | None = None
        self._kb_index_by_id: dict[str, int] = {}
        for kb_index, snippet in enumerate(self.guidance):
            if snippet.doc_id in self._kb_index_by_id:
                raise ValueError(f"Duplicate guidance doc_id: {snippet.doc_id}")
            self._kb_index_by_id[snippet.doc_id] = kb_index

        self._passages = [f"{item.title}. {item.text}" for item in self.guidance]
        started = time.perf_counter()
        self.embeddings = _l2_normalise(
            self.embedder.embed_passages(self._passages)
        )
        self.embedding_duration_ms = (time.perf_counter() - started) * 1000.0
        if self.embeddings.shape[0] != len(self.guidance):
            raise ValueError("The Embedder returned a different vector count than passages.")

        self.client = _get_shared_client()
        self.collection_name = f"guidance-{uuid4().hex}"
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.collection.upsert(
            ids=[item.doc_id for item in self.guidance],
            embeddings=self.embeddings.tolist(),
            documents=self._passages,
        )

    @property
    def snippet_count(self) -> int:
        return len(self.guidance)

    def search(self, message: str, top_k: int = GUIDANCE_TOP_K) -> list[GuidanceMatch]:
        """Return ranked matches without threshold filtering."""
        limit = min(max(top_k, 0), self.snippet_count)
        if limit == 0:
            return []
        query = self.embedder.embed_queries([message])[0]
        result = self.collection.query(
            query_embeddings=[np.asarray(query, dtype=np.float32).tolist()],
            n_results=limit,
            include=["distances"],
        )
        ids = list(result["ids"][0])
        distances = [float(value) for value in result["distances"][0]]
        matches: list[GuidanceMatch] = []
        for doc_id, distance in zip(ids, distances, strict=True):
            kb_index = self._kb_index_by_id[doc_id]
            score = max(0.0, min(1.0, 1.0 - distance))
            matches.append(
                GuidanceMatch(
                    snippet=self.guidance[kb_index],
                    score=round(score, 4),
                    kb_index=kb_index,
                )
            )
        matches.sort(key=lambda match: (-match.score, match.kb_index))
        return matches

    def near_duplicate_pairs(self) -> list[NearDuplicatePair]:
        similarities = self.embeddings @ self.embeddings.T
        pairs: list[NearDuplicatePair] = []
        for index_a in range(self.snippet_count):
            for index_b in range(index_a + 1, self.snippet_count):
                similarity = float(similarities[index_a][index_b])
                if similarity < NEAR_DUPLICATE_SIMILARITY:
                    continue
                pairs.append(
                    NearDuplicatePair(
                        doc_id_a=self.guidance[index_a].doc_id,
                        doc_id_b=self.guidance[index_b].doc_id,
                        similarity=round(max(0.0, min(1.0, similarity)), 4),
                    )
                )
        return pairs

    def dispose(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

    def __enter__(self) -> "GuidanceIndex":
        return self

    def __exit__(self, *_: object) -> None:
        self.dispose()


def content_hash(guidance: Sequence[GuidanceSnippet]) -> str:
    payload = json.dumps(
        [[item.doc_id, item.title, item.text] for item in guidance],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _BuildSlot:
    __slots__ = ("lock", "waiters")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.waiters = 0


class GuidanceIndexCache:
    """Process-local LRU cache of Chroma guidance indexes."""

    def __init__(
        self,
        embedder: Embedder,
        max_size: int = MAX_CACHED_INDEXES,
    ) -> None:
        if max_size < 1:
            raise ValueError("The cache must be allowed to hold at least one index.")
        self.embedder = embedder
        self.max_size = max_size
        self._indexes: "OrderedDict[str, GuidanceIndex]" = OrderedDict()
        self._registry_lock = threading.Lock()
        self._build_slots: dict[str, _BuildSlot] = {}

    def __len__(self) -> int:
        with self._registry_lock:
            return len(self._indexes)

    @property
    def cached_hashes(self) -> list[str]:
        with self._registry_lock:
            return list(self._indexes.keys())

    def get_or_build(
        self,
        guidance: Sequence[GuidanceSnippet],
    ) -> tuple[GuidanceIndex, GuidanceStepReport]:
        key = content_hash(guidance)
        cached = self._reuse(key)
        if cached is not None:
            return cached, self._report(cached, reused=True, embedding_ms=0.0)

        slot = self._acquire_slot(key)
        try:
            with slot.lock:
                cached = self._reuse(key)
                if cached is not None:
                    return cached, self._report(cached, reused=True, embedding_ms=0.0)
                load_ms_before = getattr(self.embedder, "load_duration_ms", None)
                index = GuidanceIndex(list(guidance), self.embedder, content_hash=key)
                embedding_ms = float(index.embedding_duration_ms)
                load_ms_after = getattr(self.embedder, "load_duration_ms", None)
                if load_ms_before is None and load_ms_after is not None:
                    embedding_ms -= float(load_ms_after)
                self._register(key, index)
                return index, self._report(
                    index,
                    reused=False,
                    embedding_ms=max(embedding_ms, 0.0),
                )
        finally:
            self._release_slot(key)

    def clear(self) -> None:
        with self._registry_lock:
            evicted = list(self._indexes.values())
            self._indexes.clear()
        for index in evicted:
            index.dispose()

    def _reuse(self, key: str) -> GuidanceIndex | None:
        with self._registry_lock:
            index = self._indexes.get(key)
            if index is None:
                return None
            self._indexes.move_to_end(key)
            return index

    def _register(self, key: str, index: GuidanceIndex) -> None:
        with self._registry_lock:
            self._indexes[key] = index
            self._indexes.move_to_end(key)
            evicted: list[GuidanceIndex] = []
            while len(self._indexes) > self.max_size:
                _, victim = self._indexes.popitem(last=False)
                evicted.append(victim)
        for victim in evicted:
            victim.dispose()

    def _acquire_slot(self, key: str) -> _BuildSlot:
        with self._registry_lock:
            slot = self._build_slots.get(key)
            if slot is None:
                slot = _BuildSlot()
                self._build_slots[key] = slot
            slot.waiters += 1
            return slot

    def _release_slot(self, key: str) -> None:
        with self._registry_lock:
            slot = self._build_slots.get(key)
            if slot is None:
                return
            slot.waiters -= 1
            if slot.waiters <= 0:
                del self._build_slots[key]

    def _report(
        self,
        index: GuidanceIndex,
        *,
        reused: bool,
        embedding_ms: float,
    ) -> GuidanceStepReport:
        load_ms = getattr(self.embedder, "load_duration_ms", None)
        report = GuidanceStepReport(
            reused=reused,
            snippet_count=index.snippet_count,
            embedding_ms=max(embedding_ms, 0.0),
            model_load_ms=None if load_ms is None else max(float(load_ms), 0.0),
        )
        index.last_step_report = report
        return report


def embed_guidance(
    validated_guidance: Sequence[GuidanceSnippet],
    cache: GuidanceIndexCache,
) -> GuidanceIndex:
    """Embed and cache one Knowledge Base."""
    index, _report = cache.get_or_build(validated_guidance)
    return index
