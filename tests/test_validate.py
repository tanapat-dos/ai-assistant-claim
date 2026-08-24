"""Step 1: validate claims and guidance before any model work."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.main import MAX_FILE_BYTES, UploadedFile, validate_inputs
from app.models import ClaimMessage


def test_valid_claims_are_accepted(claims: list[ClaimMessage]) -> None:
    validated_claims, validated_guidance = validate_inputs(claims)

    assert [claim.claim_id for claim in validated_claims] == [
        "CLM-1001",
        "CLM-1002",
        "CLM-1003",
        "CLM-1004",
        "CLM-1005",
        "CLM-1006",
    ]
    assert [item.doc_id for item in validated_guidance] == [
        "AUTO-REPAIR-001",
        "AUTO-INJURY-002",
        "AUTO-WATER-003",
        "AUTO-RENTAL-004",
        "AUTO-GLASS-005",
    ]


def test_malformed_fields_are_rejected() -> None:
    with pytest.raises(HTTPException) as extra_field:
        validate_inputs(
            [{"claim_id": "CLM-1", "message": "Need a repair shop", "debug": True}]
        )
    assert extra_field.value.status_code == 422

    csv_upload = UploadedFile(
        filename="claims.csv",
        content=b"claim_id,note\nCLM-1,Need a repair shop\n",
    )
    with pytest.raises(HTTPException) as bad_header:
        validate_inputs(csv_upload)
    assert bad_header.value.status_code == 422


def test_empty_duplicate_and_oversized_batches_are_rejected() -> None:
    with pytest.raises(HTTPException) as empty:
        validate_inputs([])
    assert empty.value.status_code == 400

    with pytest.raises(HTTPException) as duplicate:
        validate_inputs(
            [
                {"claim_id": "CLM-1", "message": "First"},
                {"claim_id": "CLM-1", "message": "Second"},
            ]
        )
    assert duplicate.value.status_code == 400

    oversized = UploadedFile(
        filename="claims.csv",
        content=b"claim_id,message\n" + b"x" * (MAX_FILE_BYTES + 1),
    )
    with pytest.raises(HTTPException) as too_large:
        validate_inputs(oversized)
    assert too_large.value.status_code == 413
