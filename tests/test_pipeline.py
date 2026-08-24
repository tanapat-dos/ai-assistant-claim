"""End-to-end offline run over the bundled claims and guidance."""

from __future__ import annotations

from app.main import TriagePipeline
from app.models import ClaimMessage, GuidanceSnippet
from app.retrieval import GuidanceIndexCache
from app.taxonomy import derive_available_classifications

from conftest import FakeGuidanceSearch, RecordingEmbedder, ScriptedGemini


ROUTES = (
    (("neck pain", "บาดเจ็บ"), "AUTO-INJURY-002"),
    (("water", "น้ำเข้า"), "AUTO-WATER-003"),
    (("rental", "รถเช่า"), "AUTO-RENTAL-004"),
    (("windscreen", "กระจก"), "AUTO-GLASS-005"),
    (("repair shop", "อู่"), "AUTO-REPAIR-001"),
)


def _doc_id_for(message: str) -> str | None:
    text = message.casefold()
    negated_injury = "no injury" in text or "ไม่มีผู้บาดเจ็บ" in text
    for keywords, doc_id in ROUTES:
        if negated_injury and doc_id == "AUTO-INJURY-002":
            continue
        if any(keyword in text for keyword in keywords):
            return doc_id
    return None


def _search(guidance: list[GuidanceSnippet]) -> FakeGuidanceSearch:
    by_id = {item.doc_id: item for item in guidance}

    def rank(message: str):
        doc_id = _doc_id_for(message)
        if doc_id is None:
            return [(item.doc_id, item.title, item.text, 0.30) for item in guidance]
        top = by_id[doc_id]
        return [
            (top.doc_id, top.title, top.text, 0.84),
            *[
                (item.doc_id, item.title, item.text, 0.40)
                for item in guidance
                if item.doc_id != doc_id
            ],
        ]

    return FakeGuidanceSearch(rank, guidance=guidance, snippet_count=len(guidance))


def test_bundled_claims_get_expected_types_urgency_and_citations(
    claims: list[ClaimMessage],
    guidance: list[GuidanceSnippet],
) -> None:
    pipeline = TriagePipeline(
        index_cache=GuidanceIndexCache(RecordingEmbedder()),
        gemini=ScriptedGemini.offline(),
    )
    taxonomy = derive_available_classifications(guidance)
    search = _search(guidance)
    expected = {
        "CLM-1001": ("repair_guidance", "low", "AUTO-REPAIR-001"),
        "CLM-1002": ("water_damage", "medium", "AUTO-WATER-003"),
        "CLM-1003": ("third_party_injury_escalation", "high", "AUTO-INJURY-002"),
        "CLM-1004": ("rental_reimbursement", "low", "AUTO-RENTAL-004"),
        "CLM-1005": ("repair_guidance", "low", "AUTO-REPAIR-001"),
        "CLM-1006": ("windscreen_replacement", "low", "AUTO-GLASS-005"),
    }

    results = [pipeline.triage_claim(claim, search, taxonomy) for claim in claims]

    assert [result.claim_id for result in results] == [claim.claim_id for claim in claims]
    for result in results:
        request_type, urgency, doc_id = expected[result.claim_id]
        assert result.request_type == request_type
        assert result.urgency == urgency
        assert result.relevant_guidance[0].doc_id == doc_id
        assert set(result.model_dump()) == {
            "claim_id",
            "request_type",
            "urgency",
            "relevant_guidance",
            "recommended_next_action",
            "human_review_notes",
            "confidence",
        }
