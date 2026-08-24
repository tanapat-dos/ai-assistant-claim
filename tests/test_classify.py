"""Step 4: classify and select matching guidance in one operation."""

from __future__ import annotations

from app.classify import AMBIGUOUS_GUIDANCE_MATCH, classify_and_select_guidance
from app.models import ClaimMessage
from app.taxonomy import derive_available_classifications
from app.thresholds import RESERVED_TYPE

from conftest import FakeGuidanceSearch, GeminiOutcome, ScriptedGemini, make_snippet


def _guidance():
    return [
        make_snippet("AUTO-REPAIR-001", "Repair guidance"),
        make_snippet("AUTO-RENTAL-004", "Rental reimbursement"),
    ]


def _classify(scores: tuple[float, ...], gemini: ScriptedGemini | None = None):
    guidance = _guidance()
    results = [
        (snippet.doc_id, snippet.title, snippet.text, scores[index])
        for index, snippet in enumerate(guidance)
        if index < len(scores)
    ]
    search = FakeGuidanceSearch(results, guidance=guidance, snippet_count=len(guidance))
    return classify_and_select_guidance(
        ClaimMessage(claim_id="CLM-1", message="Please reimburse the rental car."),
        search,
        derive_available_classifications(guidance),
        gemini or ScriptedGemini.offline(),
    )


def test_confident_retrieval_selects_the_top_type_and_guidance() -> None:
    _, selected, guidance = _classify((0.81, 0.50))

    assert selected.request_type == "repair_guidance"
    assert selected.abstained is False
    assert selected.gemini_classified is False
    assert guidance is not None
    assert guidance.snippet.doc_id == "AUTO-REPAIR-001"


def test_low_score_abstains_but_thin_margin_selects_with_review() -> None:
    _, low_score, low_guidance = _classify((0.59, 0.10))
    gemini = ScriptedGemini(
        classify_outcomes=[GeminiOutcome.success("rental_reimbursement")]
    )
    _, thin_margin, thin_guidance = _classify((0.80, 0.78), gemini)

    assert low_score.request_type == RESERVED_TYPE
    assert low_score.abstained is True
    assert low_score.urgency == "low"
    assert low_score.mandatory_review is True
    assert low_guidance is None
    assert thin_margin.request_type == "repair_guidance"
    assert thin_margin.abstained is False
    assert thin_margin.mandatory_review is True
    assert AMBIGUOUS_GUIDANCE_MATCH in thin_margin.risk_flags
    assert gemini.classify_calls == []
    assert thin_guidance is not None
    assert thin_guidance.snippet.doc_id == "AUTO-REPAIR-001"


def test_gemini_fallback_accepts_members_and_rejects_unknown_labels() -> None:
    _, adopted, adopted_guidance = _classify(
        (0.40, 0.10),
        ScriptedGemini(classify_outcomes=[GeminiOutcome.success("rental_reimbursement")]),
    )
    _, replaced, replaced_guidance = _classify(
        (0.40, 0.10),
        ScriptedGemini(classify_outcomes=[GeminiOutcome.success("not_a_real_type")]),
    )

    assert adopted.request_type == "rental_reimbursement"
    assert adopted.gemini_classified is True
    assert adopted.mandatory_review is True
    assert adopted_guidance is not None
    assert adopted_guidance.snippet.doc_id == "AUTO-RENTAL-004"
    assert replaced.request_type == RESERVED_TYPE
    assert replaced.out_of_taxonomy_replaced is True
    assert replaced.gemini_classified is False
    assert replaced_guidance is None
