"""Step 4: one vector search selects the request type and its guidance.

The multilingual E5 model embeds the claim and guidance, then Chroma ranks documents by
cosine similarity. The top score supplies the type, and the top-to-second margin supplies
the abstention signal. The same helper selects the guidance document belonging to the
final type, so classification and citation cannot disagree.

`RETRIEVAL_SCORE_THRESHOLD` and `MARGIN_THRESHOLD` are uncalibrated prototype heuristics.

The type is never re-derived from the top snippet's title. `_select_type` reads
`available_classifications[top_match.kb_index]`, so the taxonomy derived once in step 3
stays the single source of truth. The two readings differ exactly where the
collection-level slug stages fire: a second snippet whose title also slugs to
`water_damage` holds the taxonomy value `water_damage_2`, and a bare `derive_slug` call
would emit `water_damage`, which is another snippet's type (Requirements 1.10, 5.2, 14.3).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

# `GeminiService` itself stays a type-only import below, because the client is injected and
# duck-typed. These two are values, not the client: the failure logger owns the single
# redaction rule for every swallowed Gemini failure, so it is imported rather than restated
# here (see `app/gemini.py`). Importing it pulls in no HTTP client -- `app/gemini.py` imports
# `google.genai` lazily inside its own call sites.
from .gemini import OPERATION_CLASSIFICATION, log_gemini_failure
from .models import ClaimMessage, GuidanceMatch, SelectedClassification, Urgency
from .safety import assess_safety
from .thresholds import (
    GUIDANCE_TOP_K,
    MARGIN_THRESHOLD,
    RESERVED_TYPE,
    RETRIEVAL_SCORE_THRESHOLD,
)

if TYPE_CHECKING:  # Imported for typing only: both are injected and duck-typed in tests.
    from .gemini import GeminiService
    from .retrieval import GuidanceIndex

logger = logging.getLogger(__name__)

# Risk_Flags this step adds on top of the untouched `assess_safety` flags. None of them
# raises urgency by itself.
LOW_SIMILARITY_ABSTENTION = "low_similarity_abstention"
AMBIGUOUS_GUIDANCE_MATCH = "ambiguous_guidance_match"
# Gemini supplied the type after an abstention. It sets `mandatory_review` but raises no
# urgency (Requirement 5.7).
LLM_FALLBACK_CLASSIFICATION = "llm_fallback_classification"
# The one bounded Gemini call errored, timed out, returned empty text or failed schema
# validation, so the Reserved_Type stands (Requirement 5.13).
GEMINI_CLASSIFICATION_UNAVAILABLE = "gemini_classification_unavailable"
# Gemini answered with a value that is not a member of `available_classifications`, so the
# Reserved_Type was substituted (Requirements 5.8, 14.4).
OUT_OF_TAXONOMY_CLASSIFICATION = "out_of_taxonomy_classification"
@dataclass(frozen=True)
class _Selection:
    """The in-progress selection passed between the three private step-4 stages.

    It carries the same decision fields as `SelectedClassification` minus the urgency
    fields, which `_resolve_urgency` supplies last. Frozen, so each stage returns a new
    value through `dataclasses.replace` instead of mutating a shared object.
    """

    request_type: str
    top_score: float
    margin: float
    abstained: bool
    reached_retrieval_threshold: bool
    risk_flags: tuple[str, ...] = ()
    gemini_classified: bool = False
    out_of_taxonomy_replaced: bool = False
    mandatory_review: bool = False


def classify_and_select_guidance(  # Step 4 (+ step 4.1 urgency)
    claim: ClaimMessage,
    guidance_index: "GuidanceIndex",
    available_classifications: list[str],
    gemini: "GeminiService | None" = None,
) -> tuple[list[GuidanceMatch], SelectedClassification, GuidanceMatch | None]:
    """Classify one claim and select its matching guidance document.

    The ranked matches remain available for confidence calculation. Guidance is selected
    by the final `request_type`'s taxonomy position, not blindly from rank 1; this matters
    when Gemini resolves a retrieval abstention to a different valid type.
    """
    # Exactly one Guidance_Search, for min(3, snippet_count) results, with no score
    # threshold applied to the returned set (Requirement 5.1).
    top_k = min(GUIDANCE_TOP_K, guidance_index.snippet_count)
    guidance_matches = guidance_index.search(claim.message, top_k=top_k)

    selection = _select_type(
        guidance_matches, available_classifications, guidance_index.snippet_count
    )
    selection = _classify_with_gemini(claim, selection, available_classifications, gemini)
    urgency, safety_mandatory_review, safety_flags = _resolve_urgency(claim, selection)

    selected_classification = SelectedClassification(
        request_type=selection.request_type,
        urgency=urgency,
        top_score=selection.top_score,
        margin=selection.margin,
        abstained=selection.abstained,
        reached_retrieval_threshold=selection.reached_retrieval_threshold,
        gemini_classified=selection.gemini_classified,
        out_of_taxonomy_replaced=selection.out_of_taxonomy_replaced,
        mandatory_review=safety_mandatory_review or selection.mandatory_review,
        # Urgency_Rules flags first, then this step's flags, de-duplicated in that order.
        risk_flags=list(dict.fromkeys([*safety_flags, *selection.risk_flags])),
    )
    selected_guidance = _guidance_for_type(
        guidance_index,
        available_classifications,
        guidance_matches,
        selected_classification.request_type,
    )
    return guidance_matches, selected_classification, selected_guidance


def _guidance_for_type(
    guidance_index: "GuidanceIndex",
    available_classifications: list[str],
    guidance_matches: list[GuidanceMatch],
    request_type: str,
) -> GuidanceMatch | None:
    """Return the one guidance document mapped to `request_type`, or none for unknown."""
    if request_type == RESERVED_TYPE:
        return None

    try:
        kb_index = available_classifications.index(request_type)
    except ValueError as error:
        raise ValueError(
            f"The selected request_type is not in this taxonomy: {request_type!r}."
        ) from error

    if kb_index >= len(guidance_index.guidance):
        raise ValueError(
            f"The selected request_type has no guidance document: {request_type!r}."
        )

    score = next(
        (match.score for match in guidance_matches if match.kb_index == kb_index),
        0.0,
    )
    return GuidanceMatch(
        snippet=guidance_index.guidance[kb_index],
        score=score,
        kb_index=kb_index,
    )


def _select_type(
    guidance_matches: list[GuidanceMatch],
    available_classifications: list[str],
    snippet_count: int,
) -> _Selection:
    """Select the top result when it reaches the score threshold.

    A thin top-to-second margin no longer discards the top result or invokes Gemini. It
    marks the selected result as ambiguous and requires human review. Only a missing or
    below-threshold top score abstains to the Reserved_Type.
    """
    # The second score is 0.0 when the Knowledge_Base holds a single snippet, which is the
    # same convention `calculate_confidence` uses, so the two never disagree.
    top_score = guidance_matches[0].score if guidance_matches else 0.0
    second_score = guidance_matches[1].score if len(guidance_matches) > 1 else 0.0
    # The index already rounds every score to 4 decimal places, so the difference is
    # rounded to the same precision. Without it `0.70 - 0.67` is 0.029999999999999969 in
    # binary floating point can move an exact decimal boundary below its intended value.
    margin = round(max(top_score - second_score, 0.0), 4)
    reached_retrieval_threshold = top_score >= RETRIEVAL_SCORE_THRESHOLD

    def abstain(flag: str) -> _Selection:
        return _Selection(
            request_type=RESERVED_TYPE,
            top_score=top_score,
            margin=margin,
            abstained=True,
            reached_retrieval_threshold=reached_retrieval_threshold,
            risk_flags=(flag,),
        )

    if not guidance_matches or not reached_retrieval_threshold:
        return abstain(LOW_SIMILARITY_ABSTENTION)  # 5.6: nothing is similar enough
    top_match = guidance_matches[0]
    derived_types = available_classifications[:-1]  # the Reserved_Type is last
    if not 0 <= top_match.kb_index < len(derived_types):
        raise ValueError(
            "The Guidance_Search result does not belong to this taxonomy: "
            f"kb_index {top_match.kb_index} with {len(derived_types)} derived types."
        )
    # Requirement 5.2, read through the taxonomy by `kb_index` and never re-derived from
    # the title (see the module docstring for why indexing is the only correct reading).
    ambiguous = snippet_count > 1 and margin < MARGIN_THRESHOLD
    return _Selection(
        request_type=derived_types[top_match.kb_index],
        top_score=top_score,
        margin=margin,
        abstained=False,
        reached_retrieval_threshold=True,
        risk_flags=(AMBIGUOUS_GUIDANCE_MATCH,) if ambiguous else (),
        mandatory_review=ambiguous,
    )


def _classify_with_gemini(
    claim: ClaimMessage,
    selection: _Selection,
    available_classifications: list[str],
    gemini: "GeminiService | None",
) -> _Selection:
    """The bounded Gemini fallback for an abstention, plus the membership check.

    The fallback runs only when the Classifier abstained **and** a credential exists, so a
    confident retrieval selection is never second-guessed and an offline run never leaves
    this function (Requirement 5.7). At most one call is made and it is never retried: a
    failure is a final answer, not something to try again inside the same claim.

    Three outcomes, matching the design's step-4 flowchart:

    * **Failure** (error or empty text) keeps the Reserved_Type, selects no guidance, and
      records `gemini_classification_unavailable`; step 5 then appends the note that
      automatic classification could not be completed
      (Requirement 5.13). Every failure shape is caught, because the exception type is the
      transport's choice, not ours. Catching them all makes the four indistinguishable to the
      caller on purpose, which is why one WARNING naming the failure class is logged before
      the flag is raised: the operator can tell a rejected credential from a timeout even
      though the Triage_Result cannot.
    * **A non-member value** is substituted by the Reserved_Type with
      `out_of_taxonomy_replaced` and `out_of_taxonomy_classification`, so the disclosure of
      Requirement 14.4 can be written from the flag. This membership check is the *only*
      structural enforcement left: the response schema types `request_type` as a plain
      string with no enum, because the taxonomy exists only at runtime (Requirements 5.8,
      14.6).
    * **A member value** is adopted verbatim and marks the claim for mandatory human review
      with `llm_fallback_classification`. `unknown` is itself a member — the prompt offers it
      as the "none of the others applies" answer — so Gemini answering `unknown` is an
      adoption, not a failure.

    Membership is exact, case-sensitive equality after whitespace stripping
    (Requirement 14.3), which is what keeps the emitted type inside
    `available_classifications` on every path (Requirement 1.10).
    """
    if not selection.abstained or gemini is None or not gemini.available:
        return selection

    try:
        # The one and only call for this claim (Requirements 5.7, 5.12).
        classification = gemini.classify(claim, available_classifications)
    except Exception as error:  # noqa: BLE001 - every failure shape degrades to one outcome
        # The Risk_Flag tells the caller *that* the call failed; this WARNING is the only
        # place the server learns *which class* of failure it was. `model` is read through
        # `getattr` because the client is duck-typed: an injected double need not carry one.
        log_gemini_failure(
            logger,
            OPERATION_CLASSIFICATION,
            error,
            getattr(gemini, "model", None),
        )
        return _flagged(selection, GEMINI_CLASSIFICATION_UNAVAILABLE)

    # The production Gemini adapter returns a plain string. Accepting `.request_type` as
    # well keeps lightweight test doubles and older adapters compatible.
    proposed_type = (
        classification
        if isinstance(classification, str)
        else classification.request_type
    ).strip()
    if proposed_type not in available_classifications:
        return _flagged(
            replace(
                selection,
                request_type=RESERVED_TYPE,
                out_of_taxonomy_replaced=True,
            ),
            OUT_OF_TAXONOMY_CLASSIFICATION,
        )

    return _flagged(
        replace(
            selection,
            request_type=proposed_type,
            gemini_classified=True,
            mandatory_review=True,
        ),
        LLM_FALLBACK_CLASSIFICATION,
    )


def _flagged(selection: _Selection, flag: str) -> _Selection:
    """Append one Risk_Flag, keeping the abstention flag that already named the cause."""
    if flag in selection.risk_flags:
        return selection
    return replace(selection, risk_flags=(*selection.risk_flags, flag))


def _resolve_urgency(
    claim: ClaimMessage,
    selection: _Selection,
) -> tuple[Urgency, bool, list[str]]:
    """Resolve urgency from claim text, independently of the dynamic taxonomy.

    Classification uncertainty controls human review rather than operational urgency.
    Gemini may choose a type, but it never supplies or modifies urgency.
    """
    safety = assess_safety(claim.message)
    mandatory_review = safety.mandatory_review or selection.abstained
    return safety.urgency_floor, mandatory_review, list(safety.risk_flags)


