"""Step 7: emit the frozen seven-key result."""

from __future__ import annotations

from app.models import ClaimMessage, GeminiResponseText
from app.output import format_triage_result

from conftest import make_match, make_selection

TRIAGE_KEYS = {
    "claim_id",
    "request_type",
    "urgency",
    "relevant_guidance",
    "recommended_next_action",
    "human_review_notes",
    "confidence",
}


def test_result_has_exactly_the_seven_keys() -> None:
    result = format_triage_result(
        ClaimMessage(claim_id="CLM-1004", message="Please reimburse the rental."),
        make_selection("rental_reimbursement", urgency="medium"),
        make_match("AUTO-RENTAL-004", 0.81, 1, "Rental reimbursement"),
        GeminiResponseText(
            relevant_guidance=[],
            recommended_next_action="Verify rental coverage.",
            human_review_notes="Review the receipt.",
        ),
        0.88,
    )

    payload = result.model_dump()
    assert set(payload) == TRIAGE_KEYS
    assert payload["claim_id"] == "CLM-1004"
    assert payload["relevant_guidance"][0]["doc_id"] == "AUTO-RENTAL-004"
    assert payload["confidence"] == 0.88
