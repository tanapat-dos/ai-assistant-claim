"""Step 7: assemble the frozen seven-key Triage_Result.

This module is the only place a `TriageResponse` is constructed, which is what makes the
output contract of Requirement 13 checkable in one file: exactly the seven keys, no null
value, `claim_id` copied character for character, and `relevant_guidance` holding exactly
one entry when a citation exists and zero entries otherwise.

It is also where Risk_Flags become visible to the caller. Risk_Flags map to none of the
seven keys (Requirement 13.1), so the two that change how the emitted `request_type` should
be read -- an out-of-taxonomy value replaced by the Reserved_Type (Requirement 14.4) and a
Gemini-supplied classification (Requirement 5.7) -- are appended to `human_review_notes`
here as plain sentences. Every other Risk_Flag is disclosed by the step 6 templates.

`urgency` arrives already resolved by the frozen `app/safety.py` rules and carries no
confidence value of its own (Requirements 12.1, 12.2).
"""

from __future__ import annotations

import re

from .models import (
    ClaimMessage,
    GeminiResponseText,
    GuidanceMatch,
    RelevantGuidance,
    SelectedClassification,
    TriageResponse,
)
from .thresholds import THAI_CHARACTER_THRESHOLD

# The two text fields of a Triage_Result are bounded 1-1000 characters and `reason` is
# bounded 1-500 (Requirement 13.2), so every string built here is truncated before the
# model sees it.
MAX_TEXT_LENGTH = 1_000
MAX_REASON_LENGTH = 500
MAX_TITLE_CHARS_IN_REASON = 100

_THAI_CHARACTER = re.compile(r"[\u0E00-\u0E7F]")
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RUN = re.compile(r"\s+")

# Sentence pairs indexed by language. Only prose is translated: the Reserved_Type
# `unknown` stays English in both, matching Requirement 14.1.
_OUT_OF_TAXONOMY_SENTENCE = {
    "en": (
        "An out-of-taxonomy classification was replaced with unknown; "
        "a human must set the request type."
    ),
    "th": (
        "ประเภทคำขอที่ได้ไม่อยู่ในรายการที่ใช้ได้ จึงถูกแทนด้วย unknown "
        "กรุณาให้เจ้าหน้าที่กำหนดประเภทคำขอ"
    ),
}
_GEMINI_CLASSIFIED_SENTENCE = {
    "en": (
        "The guidance search was not confident, so Gemini classified this claim; "
        "verify the request type."
    ),
    "th": (
        "การค้นหาคู่มือไม่มั่นใจพอ จึงใช้ Gemini ช่วยจำแนก "
        "กรุณาตรวจสอบประเภทคำขอ"
    ),
}


def _response_language(message: str) -> str:
    """Thai when the claim message holds at least 3 Thai characters, English otherwise.

    Same rule as step 6 (Requirement 10.5): only the claim `message` is counted, never the
    guidance text, so a Thai document cited for an English claim keeps the notes English.
    """
    thai_characters = _THAI_CHARACTER.findall(message)
    return "th" if len(thai_characters) >= THAI_CHARACTER_THRESHOLD else "en"


def _truncate_at_word_boundary(value: str, limit: int) -> str:
    """Trim `value` to at most `limit` characters, cutting at the last space when there is
    one inside the limit. Thai text carries no spaces, so it falls back to a hard cut.
    """
    trimmed = value.strip()
    if limit <= 0:
        return ""
    if len(trimmed) <= limit:
        return trimmed
    window = trimmed[:limit]
    boundary = window.rfind(" ")
    if boundary > 0:
        window = window[:boundary]
    return window.rstrip()


def _sanitised_title(title: str) -> str:
    """Guidance text is untrusted input, so a title reused as prose is stripped of control
    characters, collapsed to single spaces and truncated (Requirement 10.11).
    """
    cleaned = _WHITESPACE_RUN.sub(" ", _CONTROL_CHARACTERS.sub(" ", title)).strip()
    return _truncate_at_word_boundary(cleaned, MAX_TITLE_CHARS_IN_REASON)


def _citation_reason(
    cited_guidance: GuidanceMatch,
    response_text: GeminiResponseText,
    language: str,
) -> str:
    """The reason string for the single citation.

    Step 5 already produced one reason per cited `doc_id` -- Gemini output whose citations
    differ from the cited `doc_id` values is discarded whole and replaced by templates -- so
    the first entry is normally used verbatim. The deterministic sentence below only covers
    the empty-list case, so that a present citation can never emit a null or empty reason.
    """
    if response_text.relevant_guidance:
        reason = response_text.relevant_guidance[0].reason.strip()
        if reason:
            return _truncate_at_word_boundary(reason, MAX_REASON_LENGTH)

    title = _sanitised_title(cited_guidance.snippet.title)
    if language == "th":
        return _truncate_at_word_boundary(
            f'เอกสารคู่มือ "{title}" ตรงกับข้อความของเคลมนี้มากที่สุด '
            "กรุณาให้เจ้าหน้าที่ยืนยันว่าใช้ได้",
            MAX_REASON_LENGTH,
        )
    return _truncate_at_word_boundary(
        f'Guidance document "{title}" is the closest match to this claim message; '
        "a human must confirm that it applies.",
        MAX_REASON_LENGTH,
    )


def _disclosure_sentences(
    selected_classification: SelectedClassification,
    language: str,
) -> list[str]:
    """The Risk_Flag-driven sentences, in a fixed order so output stays deterministic.

    In practice the two are mutually exclusive: a replaced out-of-taxonomy value keeps the
    Reserved_Type, which means Gemini did not supply the emitted type. Both are handled
    anyway so the disclosure never depends on that coupling holding.
    """
    sentences: list[str] = []
    if selected_classification.out_of_taxonomy_replaced:
        sentences.append(_OUT_OF_TAXONOMY_SENTENCE[language])  # Requirement 14.4
    if selected_classification.gemini_classified:
        sentences.append(_GEMINI_CLASSIFIED_SENTENCE[language])  # Requirement 5.7
    return sentences


def _human_review_notes(
    base_notes: str,
    selected_classification: SelectedClassification,
    language: str,
) -> str:
    """Append the disclosure sentences to the step 6 notes inside the 1000-character bound.

    The room the sentences need is reserved *before* the step 6 notes are truncated, so a
    long set of template notes can never push a required disclosure out of the field.
    """
    sentences = _disclosure_sentences(selected_classification, language)
    if not sentences:
        return _truncate_at_word_boundary(base_notes, MAX_TEXT_LENGTH)

    disclosure = " ".join(sentences)[:MAX_TEXT_LENGTH].strip()
    budget = MAX_TEXT_LENGTH - len(disclosure) - 1
    kept_notes = _truncate_at_word_boundary(base_notes, budget)
    if not kept_notes:
        return disclosure
    return f"{kept_notes} {disclosure}"


def format_triage_result(  # Step 7
    claim: ClaimMessage,
    selected_classification: SelectedClassification,
    cited_guidance: GuidanceMatch | None,
    response_text: GeminiResponseText,
    confidence: float,
) -> TriageResponse:
    """Build the seven-key Triage_Result for one claim.

    `claim_id` is copied character for character with no truncation, case change or
    reformatting (Requirement 13.3). The cited `doc_id` is read from `cited_guidance`, never
    from the model output, which is what keeps it a member of the current Knowledge_Base
    (Requirements 13.6, 13.8).
    """
    language = _response_language(claim.message)

    # Exactly one entry when step 5 cited the top-ranked match, zero otherwise
    # (Requirements 13.7, 5.9). No other rank can appear here (Requirement 13.6).
    relevant_guidance = (
        []
        if cited_guidance is None
        else [
            RelevantGuidance(
                doc_id=cited_guidance.snippet.doc_id,
                reason=_citation_reason(cited_guidance, response_text, language),
            )
        ]
    )

    return TriageResponse(
        claim_id=claim.claim_id,
        request_type=selected_classification.request_type,
        urgency=selected_classification.urgency,
        relevant_guidance=relevant_guidance,
        recommended_next_action=_truncate_at_word_boundary(
            response_text.recommended_next_action, MAX_TEXT_LENGTH
        ),
        human_review_notes=_human_review_notes(
            response_text.human_review_notes, selected_classification, language
        ),
        confidence=confidence,
    )
