"""Pydantic models for the Knowledge_Base-driven triage pipeline.

`request_type` is no longer a fixed Literal: the Knowledge_Base defines the taxonomy, so the
type is validated by shape (`TypeSlug`) and by membership in `available_classifications` at
step 4. `urgency` stays a fixed Literal (Requirement 14.9).
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from app.thresholds import MAX_SLUG_LENGTH

# Requirement 14.1: digits, underscores and letters only; no leading underscore, no trailing
# underscore, and no run of two or more underscores. `[^\W_]` is a Unicode word character
# minus the underscore, so a Thai slug is a valid value.
SLUG_PATTERN = re.compile(r"^[^\W_]+(?:_[^\W_]+)*$", re.UNICODE)

# The pattern alone accepts uppercase letters, so uppercase ASCII is rejected separately to
# match the Slug_Deriver rule of Requirement 2.3 (lowercase `A`-`Z`, leave the rest alone).
_ASCII_UPPERCASE = re.compile(r"[A-Z]")


def _check_slug_shape(value: str) -> str:
    if _ASCII_UPPERCASE.search(value):
        raise ValueError("must not contain uppercase ASCII letters A-Z")
    if not SLUG_PATTERN.match(value):
        raise ValueError(
            "must contain only digits, underscores and letters, with no leading or "
            "trailing underscore and no run of two or more underscores"
        )
    return value


TypeSlug = Annotated[
    str,
    StringConstraints(min_length=1, max_length=MAX_SLUG_LENGTH, strip_whitespace=True),
    AfterValidator(_check_slug_shape),
]

# `RequestType` exists only so the frozen `app/safety.py` keeps importing and annotating
# (`from app.models import RequestType`, `request_type: RequestType`). It is a type ALIAS of
# the constrained slug string: it is not a Literal, it enumerates nothing, and it is not a
# title-to-type mapping of any kind (Requirement 3.5). The taxonomy is defined at runtime by
# `app/taxonomy.py` from the Knowledge_Base titles, and membership is enforced against
# `available_classifications` at step 4.
RequestType = TypeSlug

Urgency = Literal["low", "medium", "high"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ClaimMessage(StrictModel):
    claim_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=10_000)


class GuidanceSnippet(StrictModel):
    doc_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=20_000)


class RelevantGuidance(StrictModel):
    doc_id: str = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=1, max_length=500)


class TriageResponse(StrictModel):
    """The frozen seven-key output contract (Requirement 13.1)."""

    claim_id: str  # copied from the input claim character for character (Requirement 13.3)
    request_type: TypeSlug
    urgency: Urgency
    relevant_guidance: list[RelevantGuidance] = Field(max_length=1)
    recommended_next_action: str = Field(min_length=1, max_length=1_000)
    human_review_notes: str = Field(min_length=1, max_length=1_000)
    confidence: float = Field(ge=0.0, le=1.0)


class GeminiClassification(StrictModel):
    # Requirement 14.6: a plain string with no enum constraint. Membership in
    # available_classifications is enforced after the response, not by the schema.
    request_type: str = Field(min_length=1, max_length=100)
    urgency: Urgency
    evidence: list[str] = Field(default_factory=list, max_length=6)
    risk_flags: list[str] = Field(default_factory=list, max_length=8)


class GeminiResponseText(StrictModel):
    relevant_guidance: list[RelevantGuidance]
    recommended_next_action: str = Field(min_length=1, max_length=1_000)
    human_review_notes: str = Field(min_length=1, max_length=1_000)


class SafetyAssessment(StrictModel):
    urgency_floor: Urgency
    mandatory_review: bool
    risk_flags: list[str]


class GuidanceMatch(StrictModel):
    snippet: GuidanceSnippet
    score: float = Field(ge=0.0, le=1.0)
    kb_index: int = Field(ge=0)  # Knowledge_Base input order, used for tie-breaks


class SelectedClassification(StrictModel):
    request_type: TypeSlug
    urgency: Urgency
    top_score: float = Field(ge=0.0, le=1.0)
    margin: float = Field(ge=0.0, le=1.0)
    abstained: bool  # Classifier fell back to the Reserved_Type
    reached_retrieval_threshold: bool  # top_score >= RETRIEVAL_SCORE_THRESHOLD
    gemini_classified: bool  # Gemini supplied the type after abstention
    out_of_taxonomy_replaced: bool  # Gemini value was replaced by the Reserved_Type
    mandatory_review: bool
    risk_flags: list[str]


class NearDuplicatePair(StrictModel):
    doc_id_a: str
    doc_id_b: str
    similarity: float = Field(ge=0.0, le=1.0)


class GuidanceStepReport(StrictModel):
    reused: bool
    snippet_count: int = Field(ge=1, le=100)
    embedding_ms: float = Field(ge=0.0)
    model_load_ms: float | None = Field(default=None, ge=0.0)


class GeminiCheckReport(StrictModel):
    """The credential-probe outcome: does the resolved Gemini credential actually work?

    The report carries no credential and no substring of one: `model` is the configured
    model name and `detail` is written by this application, never copied from an upstream
    exception message (Requirement 10.15).
    """

    configured: bool  # a credential was resolved, from the session header or the environment
    model: str = Field(min_length=1, max_length=200)  # so a wrong GEMINI_MODEL is visible
    ok: bool  # the probe call succeeded
    detail: str = Field(min_length=1, max_length=300)


class GuidancePreparationReport(StrictModel):
    available_classifications: list[TypeSlug] = Field(min_length=2, max_length=101)
    guidance_step: GuidanceStepReport
    near_duplicate_pairs: list[NearDuplicatePair]
