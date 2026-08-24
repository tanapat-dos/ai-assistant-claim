"""Step 6: confidence is top vector support, with explicit fallback rules."""

from __future__ import annotations

from app.confidence import calculate_confidence
from app.thresholds import GEMINI_FALLBACK_CONFIDENCE, RESERVED_TYPE

from conftest import make_match, make_selection


def test_vector_confidence_is_the_top_score_and_ignores_margin() -> None:
    selected = make_selection("repair_guidance", top_score=0.80, margin=0.20)
    matches = [make_match("DOC-1", 0.80, 0), make_match("DOC-2", 0.60, 1)]
    thin_margin = [make_match("DOC-1", 0.80, 0), make_match("DOC-2", 0.79, 1)]

    assert calculate_confidence(selected, matches) == 0.80
    assert calculate_confidence(selected, thin_margin) == 0.80


def test_unknown_confidence_is_zero() -> None:
    selected = make_selection(
        RESERVED_TYPE,
        abstained=True,
        reached_retrieval_threshold=True,
        top_score=0.80,
        margin=0.01,
    )
    matches = [make_match("DOC-1", 0.80, 0), make_match("DOC-2", 0.79, 1)]

    assert calculate_confidence(selected, matches) == 0.0


def test_gemini_confidence_is_fixed_and_ignores_urgency() -> None:
    selected = make_selection(
        "rental_reimbursement",
        urgency="high",
        gemini_classified=True,
        mandatory_review=True,
        top_score=0.40,
        margin=0.30,
        reached_retrieval_threshold=False,
    )
    matches = [make_match("DOC-1", 0.40, 0), make_match("DOC-2", 0.10, 1)]
    low = selected.model_copy(update={"urgency": "low"})

    assert calculate_confidence(selected, matches) == GEMINI_FALLBACK_CONFIDENCE
    assert calculate_confidence(low, matches) == GEMINI_FALLBACK_CONFIDENCE
