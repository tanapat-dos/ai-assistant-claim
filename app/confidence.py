"""One explainable confidence number per claim.

For a vector-selected type, confidence is simply the top cosine-search score. Margin is an
internal ambiguity signal that can require human review, but it does not alter confidence.
The number remains a ranking heuristic rather than a calibrated probability.
"""

from __future__ import annotations

from .models import GuidanceMatch, SelectedClassification
from .thresholds import (
    GEMINI_FALLBACK_CONFIDENCE,
    RESERVED_TYPE,
)


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _score_at(guidance_matches: list[GuidanceMatch], rank: int) -> float:
    """The clamped score of one rank, or 0.0 when that rank does not exist.

    Requirement 11.1 uses 0.0 when the Guidance_Search returned no ranked result, and
    Requirement 11.2 uses 0.0 for the second score when fewer than two ranked results
    exist. Both are the same rule, so one helper covers them.
    """
    if rank >= len(guidance_matches):
        return 0.0
    return _clamp(guidance_matches[rank].score, 0.0, 1.0)


def calculate_confidence(  # Step 6
    selected_classification: SelectedClassification,
    guidance_matches: list[GuidanceMatch],
) -> float:
    """Return top vector support, zero for unknown, or the Gemini fallback heuristic."""
    if selected_classification.request_type == RESERVED_TYPE:
        return 0.0
    if selected_classification.gemini_classified:
        return GEMINI_FALLBACK_CONFIDENCE
    if not selected_classification.reached_retrieval_threshold:
        return 0.0
    return round(_score_at(guidance_matches, 0), 2)
