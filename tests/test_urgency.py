"""Step 4.1: urgency stays a local safety decision."""

from __future__ import annotations

from app.safety import assess_safety


def test_injury_language_raises_the_urgency_floor() -> None:
    safety = assess_safety(
        "Third-party claimant has neck pain and threatens legal action."
    )

    assert safety.urgency_floor == "high"
    assert safety.mandatory_review is True
    assert "injury" in safety.risk_flags
    assert "legal" in safety.risk_flags


def test_negated_injury_does_not_create_injury_risk() -> None:
    safety = assess_safety(
        "Vehicle is still drivable. No injury mentioned. No one is injured. "
        "ไม่มีผู้บาดเจ็บ Which repair shop can they use?"
    )

    assert "injury" not in safety.risk_flags
    assert safety.urgency_floor == "low"


def test_expanded_thai_phrases_raise_urgency_without_a_request_type() -> None:
    safety = assess_safety("รถขับไม่ได้และน้ำท่วมรถ ต้องดำเนินการเร่งด่วน")

    assert safety.urgency_floor == "medium"
    assert "emergency" in safety.risk_flags
    assert "water_or_mold" in safety.risk_flags
