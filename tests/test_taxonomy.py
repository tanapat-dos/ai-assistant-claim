"""Step 3: derive available request types from guidance titles."""

from __future__ import annotations

from app.taxonomy import derive_available_classifications, derive_slug

from conftest import make_snippet


def test_titles_normalise_to_request_types() -> None:
    assert derive_slug("Repair guidance", "AUTO-REPAIR-001", 0) == "repair_guidance"
    assert derive_slug("Rental reimbursement", "AUTO-RENTAL-004", 3) == "rental_reimbursement"


def test_duplicate_and_reserved_titles_are_suffixed() -> None:
    taxonomy = derive_available_classifications(
        [
            make_snippet("DOC-1", "Water damage"),
            make_snippet("DOC-2", "Water damage"),
            make_snippet("DOC-3", "Unknown"),
        ]
    )

    assert taxonomy == [
        "water_damage",
        "water_damage_2",
        "unknown_2",
        "unknown",
    ]


def test_bundled_guidance_derives_the_expected_taxonomy(guidance) -> None:
    assert all("ภาษาไทย:" in snippet.text for snippet in guidance)
    assert derive_available_classifications(guidance) == [
        "repair_guidance",
        "third_party_injury_escalation",
        "water_damage",
        "rental_reimbursement",
        "windscreen_replacement",
        "unknown",
    ]
