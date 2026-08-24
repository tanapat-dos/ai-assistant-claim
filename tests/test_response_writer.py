"""Step 5: write next action and review notes from Gemini or templates."""

from __future__ import annotations

from app.models import ClaimMessage
from app.response_writer import write_response_text

from conftest import GeminiOutcome, ScriptedGemini, make_match, make_selection


def test_valid_gemini_text_is_used() -> None:
    result = write_response_text(
        ClaimMessage(claim_id="CLM-1", message="Please reimburse my rental receipt."),
        make_selection("rental_reimbursement", urgency="medium"),
        make_match("AUTO-RENTAL-004", 0.81, 1, "Rental reimbursement", "Check limits."),
        ScriptedGemini(
            write_outcomes=[
                GeminiOutcome.success(
                    recommended_next_action="Verify rental coverage and limits.",
                    human_review_notes="A handler should review the receipt.",
                )
            ]
        ),
    )

    assert result.recommended_next_action == "Verify rental coverage and limits."
    assert result.human_review_notes == "A handler should review the receipt."
    assert [item.doc_id for item in result.relevant_guidance] == ["AUTO-RENTAL-004"]


def test_invalid_gemini_output_falls_back_to_templates() -> None:
    result = write_response_text(
        ClaimMessage(claim_id="CLM-1", message="Please reimburse my rental receipt."),
        make_selection("rental_reimbursement", urgency="medium"),
        make_match("AUTO-RENTAL-004", 0.81, 1, "Rental reimbursement", "Check limits."),
        ScriptedGemini(write_outcomes=[GeminiOutcome.raises()]),
    )

    assert result.recommended_next_action.startswith("Verify rental coverage")


def test_thai_claims_get_thai_template_text() -> None:
    result = write_response_text(
        ClaimMessage(
            claim_id="CLM-TH",
            message="ลูกค้าขอเบิกค่ารถเช่าระหว่างรอซ่อม",
        ),
        make_selection("rental_reimbursement", urgency="medium"),
        make_match("AUTO-RENTAL-004", 0.81, 1, "Rental reimbursement", "Check limits."),
        ScriptedGemini.offline(),
    )

    assert any("\u0e00" <= char <= "\u0e7f" for char in result.recommended_next_action)
