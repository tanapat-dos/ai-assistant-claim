"""HTTP envelope and Gemini session-key handling."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app.gemini import CHECK_NOT_CONFIGURED
from app.main import app, get_pipeline, validate_inputs
from app.models import ClaimMessage, GeminiCheckReport, RelevantGuidance, TriageResponse

SESSION_KEY = "session-test-key-do-not-log"
TRIAGE_KEYS = {
    "claim_id",
    "request_type",
    "urgency",
    "relevant_guidance",
    "recommended_next_action",
    "human_review_notes",
    "confidence",
}


class FakePipeline:
    def __init__(self) -> None:
        self.api_keys: list[str] = []
        self.gemini = _FakeGeminiCheck()

    def with_api_key(self, api_key: str) -> "FakePipeline":
        self.api_keys.append(api_key)
        return self

    def run_batch(self, claim_source, guidance_source=None) -> list[TriageResponse]:
        claims, _guidance = validate_inputs(claim_source, guidance_source)
        return [
            TriageResponse(
                claim_id=claim.claim_id,
                request_type="repair_guidance",
                urgency="low",
                relevant_guidance=[
                    RelevantGuidance(
                        doc_id="AUTO-REPAIR-001",
                        reason="Repair guidance matched.",
                    )
                ],
                recommended_next_action="Explain approved repair-shop options.",
                human_review_notes="Confirm the selected repair option.",
                confidence=0.88,
            )
            for claim in claims
        ]


class _FakeGeminiCheck:
    def check_credential(self) -> GeminiCheckReport:
        return GeminiCheckReport(
            configured=False,
            model="gemini-3.5-flash-lite",
            ok=False,
            detail=CHECK_NOT_CONFIGURED,
        )


def test_triage_returns_a_bare_array_of_seven_key_results(
    claims: list[ClaimMessage],
) -> None:
    fake = FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake
    try:
        response = TestClient(app).post(
            "/api/triage", json=[claim.model_dump() for claim in claims]
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert [item["claim_id"] for item in body] == [claim.claim_id for claim in claims]
    assert set(body[0]) == TRIAGE_KEYS


def test_session_key_is_request_scoped_and_never_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakePipeline()
    app.dependency_overrides[get_pipeline] = lambda: fake
    try:
        client = TestClient(app)
        with caplog.at_level(logging.DEBUG):
            response = client.post(
                "/api/triage",
                json=[{"claim_id": "CLM-1", "message": "Need a repair shop"}],
                headers={"X-Gemini-API-Key": SESSION_KEY},
            )
            check = client.post(
                "/api/gemini/check",
                headers={"X-Gemini-API-Key": SESSION_KEY},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert check.status_code == 200
    assert fake.api_keys == [SESSION_KEY, SESSION_KEY]
    assert SESSION_KEY not in response.text
    assert SESSION_KEY not in check.text
    assert SESSION_KEY not in caplog.text
