"""Compact offline doubles for the slim step-based suite."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pytest
from pydantic import TypeAdapter

from app.models import (
    ClaimMessage,
    GeminiResponseText,
    GuidanceMatch,
    GuidanceSnippet,
    RelevantGuidance,
    SelectedClassification,
)
from app.thresholds import GUIDANCE_TOP_K

ROOT = Path(__file__).resolve().parent.parent
GuidanceResult = tuple[str, str, str, float]
GuidanceResults = Sequence[GuidanceResult] | Callable[[str], Sequence[GuidanceResult]]


def _unit_vector(text: str, dim: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    vector = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return vector / float(np.linalg.norm(vector))


class RecordingEmbedder:
    """Deterministic embedder that records query and passage calls."""

    def __init__(
        self,
        dim: int = 8,
        vectors: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        self.dim = dim
        self._vectors = dict(vectors or {})
        self.embed_queries_calls = 0
        self.embed_passages_calls = 0
        self.load_duration_ms: float | None = None

    def vector_for(self, text: str) -> np.ndarray:
        pinned = self._vectors.get(text)
        if pinned is None:
            return _unit_vector(text, self.dim)
        vector = np.asarray(list(pinned), dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        return vector if norm == 0.0 else vector / norm

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if prefix == "query":
            self.embed_queries_calls += 1
        else:
            self.embed_passages_calls += 1
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.vector_for(text) for text in texts])

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "query")

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "passage")


class FakeGuidanceSearch:
    """GuidanceIndex stand-in with caller-specified ranked results."""

    def __init__(
        self,
        results: GuidanceResults,
        *,
        guidance: Sequence[GuidanceSnippet] | None = None,
        snippet_count: int | None = None,
    ) -> None:
        self._results = results
        self._snippet_count = snippet_count
        self._order: list[str] = []
        self._by_id: dict[str, GuidanceSnippet] = {}
        self.searches: list[tuple[str, int]] = []
        for snippet in guidance or []:
            self._register(snippet)
        if not callable(results):
            for doc_id, title, text, _score in results:
                self._register(GuidanceSnippet(doc_id=doc_id, title=title, text=text))

    def _register(self, snippet: GuidanceSnippet) -> int:
        if snippet.doc_id not in self._by_id:
            self._by_id[snippet.doc_id] = snippet
            self._order.append(snippet.doc_id)
        return self._order.index(snippet.doc_id)

    @property
    def snippet_count(self) -> int:
        if self._snippet_count is not None:
            return self._snippet_count
        return max(len(self._order), 1)

    @property
    def guidance(self) -> list[GuidanceSnippet]:
        return [self._by_id[doc_id] for doc_id in self._order]

    def search(self, message: str, top_k: int = GUIDANCE_TOP_K) -> list[GuidanceMatch]:
        self.searches.append((message, top_k))
        rows = self._results(message) if callable(self._results) else self._results
        limit = min(max(top_k, 0), self.snippet_count)
        matches: list[GuidanceMatch] = []
        for doc_id, title, text, score in list(rows)[:limit]:
            snippet = GuidanceSnippet(doc_id=doc_id, title=title, text=text)
            matches.append(
                GuidanceMatch(snippet=snippet, score=score, kb_index=self._register(snippet))
            )
        return matches


@dataclass(frozen=True)
class GeminiOutcome:
    kind: str = "success"
    request_type: str | None = None
    recommended_next_action: str = "Scripted next action."
    human_review_notes: str = "Scripted review notes."
    error: BaseException | None = None

    @classmethod
    def success(cls, request_type: str | None = None, **kwargs: Any) -> "GeminiOutcome":
        return cls(kind="success", request_type=request_type, **kwargs)

    @classmethod
    def raises(cls, error: BaseException | None = None) -> "GeminiOutcome":
        return cls(kind="raise", error=error or RuntimeError("Scripted Gemini failure."))


@dataclass
class ScriptedGemini:
    classify_outcomes: list[GeminiOutcome] = field(default_factory=lambda: [GeminiOutcome.success()])
    write_outcomes: list[GeminiOutcome] = field(default_factory=lambda: [GeminiOutcome.success()])
    available: bool = True
    classify_calls: list[Any] = field(default_factory=list)
    write_calls: list[Any] = field(default_factory=list)

    @classmethod
    def offline(cls) -> "ScriptedGemini":
        return cls(available=False)

    def classify(self, claim: Any, available_classifications: Sequence[str]) -> str:
        if not self.available:
            raise RuntimeError("Gemini is not configured.")
        self.classify_calls.append((claim, list(available_classifications)))
        outcome = self.classify_outcomes[
            min(len(self.classify_calls) - 1, len(self.classify_outcomes) - 1)
        ]
        if outcome.kind == "raise":
            raise outcome.error or RuntimeError("Scripted Gemini failure.")
        return outcome.request_type or available_classifications[0]

    def write_response(self, *args: Any, **kwargs: Any) -> GeminiResponseText:
        if not self.available:
            raise RuntimeError("Gemini is not configured.")
        self.write_calls.append((args, kwargs))
        outcome = self.write_outcomes[min(len(self.write_calls) - 1, len(self.write_outcomes) - 1)]
        if outcome.kind == "raise":
            raise outcome.error or RuntimeError("Scripted Gemini failure.")
        cited_id = next(
            (value.snippet.doc_id for value in (*args, *kwargs.values()) if isinstance(value, GuidanceMatch)),
            None,
        )
        relevant = []
        if cited_id is not None:
            relevant = [
                RelevantGuidance(
                    doc_id=cited_id,
                    reason="The response was generated from this guidance document.",
                )
            ]
        return GeminiResponseText(
            relevant_guidance=relevant,
            recommended_next_action=outcome.recommended_next_action,
            human_review_notes=outcome.human_review_notes,
        )


def make_snippet(doc_id: str, title: str | None = None, text: str | None = None) -> GuidanceSnippet:
    return GuidanceSnippet(
        doc_id=doc_id,
        title=title or f"Guidance {doc_id}",
        text=text or f"Guidance body for {doc_id}.",
    )


def make_match(
    doc_id: str,
    score: float,
    kb_index: int,
    title: str | None = None,
    text: str | None = None,
) -> GuidanceMatch:
    return GuidanceMatch(
        snippet=make_snippet(doc_id, title, text),
        score=score,
        kb_index=kb_index,
    )


def make_selection(
    request_type: str = "repair_guidance",
    *,
    urgency: str = "low",
    top_score: float = 0.80,
    margin: float = 0.20,
    abstained: bool = False,
    reached_retrieval_threshold: bool = True,
    gemini_classified: bool = False,
    out_of_taxonomy_replaced: bool = False,
    mandatory_review: bool = False,
    risk_flags: Sequence[str] = (),
) -> SelectedClassification:
    return SelectedClassification(
        request_type=request_type,
        urgency=urgency,
        top_score=top_score,
        margin=margin,
        abstained=abstained,
        reached_retrieval_threshold=reached_retrieval_threshold,
        gemini_classified=gemini_classified,
        out_of_taxonomy_replaced=out_of_taxonomy_replaced,
        mandatory_review=mandatory_review,
        risk_flags=list(risk_flags),
    )


def load_bundled(name: str) -> Any:
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


@pytest.fixture
def claims() -> list[ClaimMessage]:
    return TypeAdapter(list[ClaimMessage]).validate_python(load_bundled("claims.json"))


@pytest.fixture
def guidance() -> list[GuidanceSnippet]:
    return TypeAdapter(list[GuidanceSnippet]).validate_python(load_bundled("guidance.json"))
