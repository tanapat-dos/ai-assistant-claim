"""Step 5: the deterministic bilingual templates behind the Response_Writer.

The pipeline must produce a usable `recommended_next_action` and `human_review_notes` for
every claim, whether or not a Gemini credential exists, so the templates in this module are
the floor the whole step stands on rather than a degraded path (Requirement 10.4).

Four rules shape what the old `app/pipeline.py` tables become here:

- **Empty citation wins over the selected type.** When `cited_guidance` is `None` the
  Reserved_Type template supplies both text fields regardless of which type was selected,
  so text implying a document was consulted can never accompany an empty
  `relevant_guidance` list (Requirement 10.12).
- **Language follows the claim message only.** Thai when the `message` holds at least
  `THAI_CHARACTER_THRESHOLD` characters in U+0E00-U+0E7F counted with repeats, English
  otherwise. Guidance text and `doc_id` values never influence the choice
  (Requirement 10.5).
- **Unmapped types and unknown `doc_id` values fall back to quoted reference material.** A
  derived type with no template entry, and a cited `doc_id` with no bundled reason, are
  described from the cited snippet: `title` cut to 100 characters, one `text` excerpt of at
  most 200 characters cut at a word boundary, control characters removed, whitespace runs
  collapsed, presented as a quotation followed by a statement that a human must confirm the
  next action. Untrusted guidance is therefore never echoed wholesale and never emitted as
  an instruction (Requirements 10.9, 10.11). A bundled reason is read only when the selected
  type has a template entry, because those sentences assert claim facts written for the type
  they belong to and would otherwise be emitted under an unrelated derived type.
- **Risk_Flags are always disclosed.** Every deterministic `human_review_notes` value ends
  with the Risk_Flags raised for the claim and a statement of whether mandatory human
  review applies, so the notes can never read as neutral while the emitted urgency is
  `high` (Requirement 10.10). A failed Gemini response-writing call raises one such flag of
  its own, `gemini_response_unavailable`, so falling back to these templates is visible in
  the output instead of looking like a successful answer.

`request_type` is never translated or transliterated: it is emitted exactly as the
Slug_Deriver produced it, and JSON keys, `urgency` literals, the Reserved_Type and `doc_id`
values stay English in both languages (Requirement 10.6). Both text fields are trimmed and
word-boundary truncated into the 1-1,000 character bound before returning
(Requirement 10.13).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING

# The Gemini *client* is still type-only below, so this module constructs nothing and opens
# nothing. These two are values: the failure logger holds the single redaction rule for every
# swallowed Gemini failure, and restating it here would be the second copy of a rule that must
# never drift. Importing it pulls in no HTTP client -- `app/gemini.py` imports `google.genai`
# lazily inside its own call sites.
from .gemini import OPERATION_RESPONSE, log_gemini_failure
from .models import (
    ClaimMessage,
    GeminiResponseText,
    GuidanceMatch,
    GuidanceSnippet,
    RelevantGuidance,
    SelectedClassification,
)
from .thresholds import RESERVED_TYPE, THAI_CHARACTER_THRESHOLD

if TYPE_CHECKING:  # Type-only: the Gemini client class is never imported at runtime.
    from .gemini import GeminiService

logger = logging.getLogger(__name__)

LANGUAGE_THAI = "th"
LANGUAGE_ENGLISH = "en"

# The step 5 counterpart of `gemini_classification_unavailable`: the one
# response-writing call errored, timed out, returned empty text, failed schema validation or
# cited guidance that was not retrieved, so the deterministic templates supplied the text.
# Without it a failed response-writing call is invisible in the output, because the templates
# are a perfectly good answer and nothing else records that Gemini was asked and could not
# answer (Requirements 10.3, 10.10).
GEMINI_RESPONSE_UNAVAILABLE = "gemini_response_unavailable"

# The two output text fields are bounded by the `TriageResponse` contract, and a
# `RelevantGuidance.reason` by the model that carries it (Requirement 13.9).
MAX_TEXT_FIELD_CHARS = 1_000
MAX_REASON_CHARS = 500

# Reference-material construction limits (Requirement 10.9).
REFERENCE_TITLE_CHARS = 100
REFERENCE_EXCERPT_CHARS = 200

# Thai script block. Counted with repeats and counted in the claim `message` only.
_THAI_CHARACTER = re.compile(r"[\u0E00-\u0E7F]")

_WHITESPACE_RUN = re.compile(r"\s+")


def response_language(message: str) -> str:
    """Pick the response language from the claim `message` alone.

    Carried over from `app/pipeline.py._response_language` unchanged in behaviour: at least
    `THAI_CHARACTER_THRESHOLD` Thai characters counted with repeats selects Thai, so a
    two-Thai-character message stays English and a three-Thai-character message switches
    (Requirement 10.5).
    """
    thai_characters = _THAI_CHARACTER.findall(message)
    return LANGUAGE_THAI if len(thai_characters) >= THAI_CHARACTER_THRESHOLD else LANGUAGE_ENGLISH


def _condense(value: str) -> str:
    """Remove control characters and collapse whitespace runs to a single space.

    Whitespace control characters become a space before removal, so `"a\\nb"` condenses to
    `"a b"` rather than to `"ab"`, and every remaining `Cc`/`Cf` character is dropped. This
    is the sanitiser every piece of untrusted guidance text passes through
    (Requirement 10.9).
    """
    cleaned: list[str] = []
    for character in value:
        if character.isspace():
            cleaned.append(" ")
        elif unicodedata.category(character) in {"Cc", "Cf"}:
            continue
        else:
            cleaned.append(character)
    return _WHITESPACE_RUN.sub(" ", "".join(cleaned)).strip()


def _truncate_at_word_boundary(value: str, limit: int) -> str:
    """Cut `value` to at most `limit` characters at the last space inside the window.

    A window with no space is cut at exactly `limit` characters, which is what keeps the
    bound hard for scripts that do not separate words with spaces, Thai included.
    """
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value.rstrip()
    window = value[:limit]
    last_space = window.rfind(" ")
    if last_space > 0:
        window = window[:last_space]
    return window.rstrip()


def _bound(value: str, limit: int) -> str:
    """Trim, sanitise, and word-boundary truncate one output field."""
    return _truncate_at_word_boundary(_condense(value), limit)


@dataclass(frozen=True)
class _LanguageTemplates:
    """One language's deterministic text, tables and framing sentences."""

    actions: dict[str, str]
    review_notes: dict[str, str]
    reasons: dict[str, str]
    reference_action: str
    reference_note: str
    reference_reason: str
    risk_flags: str
    no_risk_flags: str
    mandatory_review: str
    optional_review: str


_ENGLISH = _LanguageTemplates(
    actions={
        "repair_guidance": (
            "Explain approved repair-shop options, required documentation, "
            "and estimate submission steps."
        ),
        "water_damage": (
            "Arrange prompt review of emergency mitigation, cause of loss, "
            "policy terms, and supporting documentation."
        ),
        "third_party_injury_escalation": (
            "Escalate to liability adjuster and arrange same-day contact."
        ),
        "rental_reimbursement": (
            "Verify rental coverage, applicable limits, repair status, and "
            "approval before confirming reimbursement."
        ),
        RESERVED_TYPE: (
            "Ask for more information and route the message to a claims handler."
        ),
    },
    review_notes={
        "repair_guidance": (
            "Confirm the selected repair option and required documentation."
        ),
        "water_damage": (
            "Coverage depends on policy terms, cause of loss, and documentation. "
            "Mold or further-damage concerns require human review."
        ),
        "third_party_injury_escalation": (
            "Potential injury and legal escalation. Do not confirm liability or "
            "coverage automatically."
        ),
        "rental_reimbursement": (
            "Do not confirm reimbursement until coverage, limits, repair status, "
            "and approval are verified."
        ),
        RESERVED_TYPE: (
            "The request is unclear. A human reviewer should determine the "
            "request type and next action."
        ),
    },
    reasons={
        "AUTO-REPAIR-001": (
            "Mentions a drivable vehicle and asks which repair shop can be used."
        ),
        "AUTO-INJURY-002": "Mentions neck pain and legal threat.",
        "AUTO-WATER-003": (
            "Mentions rain water damage, emergency repair, and possible mold."
        ),
        "AUTO-RENTAL-004": (
            "Mentions a rental-car receipt, pending repair estimate, and reimbursement."
        ),
    },
    reference_action=(
        'This request type has no template entry. Cited reference material, quoted only: '
        '"{title}" - "{excerpt}". A human must confirm the next action.'
    ),
    reference_note=(
        'No template entry exists for this request type, so the cited document is quoted '
        'as reference material only: "{title}" - "{excerpt}". A human must confirm the '
        "next action."
    ),
    reference_reason=(
        'Cited reference material, quoted only: "{title}" - "{excerpt}". A human must '
        "confirm the next action."
    ),
    risk_flags="Risk flags raised: {flags}.",
    no_risk_flags="No risk flags were raised.",
    mandatory_review="Mandatory human review applies.",
    optional_review="Mandatory human review does not apply.",
)

_THAI = _LanguageTemplates(
    actions={
        "repair_guidance": (
            "อธิบายทางเลือกอู่ซ่อมในเครือข่าย เอกสารที่ต้องใช้ "
            "และขั้นตอนการส่งใบประเมินราคา"
        ),
        "water_damage": (
            "เร่งตรวจสอบการป้องกันความเสียหายเพิ่มเติม สาเหตุความเสียหาย "
            "เงื่อนไขกรมธรรม์ และเอกสารประกอบ"
        ),
        "third_party_injury_escalation": (
            "ส่งต่อให้เจ้าหน้าที่สินไหมความรับผิดและติดต่อคู่กรณีภายในวันนี้"
        ),
        "rental_reimbursement": (
            "ตรวจสอบความคุ้มครอง วงเงิน สถานะการซ่อม "
            "และการอนุมัติก่อนยืนยันการเบิกค่ารถเช่า"
        ),
        RESERVED_TYPE: (
            "ขอข้อมูลเพิ่มเติมและส่งข้อความให้เจ้าหน้าที่สินไหมตรวจสอบ"
        ),
    },
    review_notes={
        "repair_guidance": "ตรวจสอบทางเลือกอู่ซ่อมและเอกสารที่ลูกค้าต้องส่ง",
        "water_damage": (
            "ความคุ้มครองขึ้นอยู่กับเงื่อนไขกรมธรรม์ สาเหตุ และเอกสาร "
            "กรณีเชื้อราหรือความเสียหายเพิ่มเติมต้องให้เจ้าหน้าที่ตรวจสอบ"
        ),
        "third_party_injury_escalation": (
            "มีความเสี่ยงด้านการบาดเจ็บและกฎหมาย "
            "ห้ามยืนยันความรับผิดหรือความคุ้มครองโดยอัตโนมัติ"
        ),
        "rental_reimbursement": (
            "ห้ามยืนยันการจ่ายจนกว่าจะตรวจสอบความคุ้มครอง วงเงิน "
            "สถานะการซ่อม และการอนุมัติ"
        ),
        RESERVED_TYPE: (
            "คำขอยังไม่ชัดเจน ต้องให้เจ้าหน้าที่ตรวจสอบประเภทคำขอ "
            "และขั้นตอนถัดไป"
        ),
    },
    reasons={
        "AUTO-REPAIR-001": "รถยังขับได้และลูกค้าสอบถามเรื่องอู่ซ่อม",
        "AUTO-INJURY-002": "กล่าวถึงอาการบาดเจ็บและความเสี่ยงด้านกฎหมาย",
        "AUTO-WATER-003": (
            "กล่าวถึงน้ำเข้ารถ การซ่อมฉุกเฉิน และความกังวลเรื่องเชื้อรา"
        ),
        "AUTO-RENTAL-004": (
            "กล่าวถึงใบเสร็จรถเช่า สถานะการซ่อม และการขอเบิกค่าใช้จ่าย"
        ),
    },
    reference_action=(
        'ประเภทคำขอนี้ไม่มีข้อความสำเร็จรูป จึงยกข้อความอ้างอิงจากเอกสารที่อ้างถึงเท่านั้น: '
        '"{title}" - "{excerpt}" เจ้าหน้าที่ต้องยืนยันขั้นตอนถัดไป'
    ),
    reference_note=(
        'ไม่มีข้อความสำเร็จรูปสำหรับประเภทคำขอนี้ จึงยกเอกสารที่อ้างถึงเป็นข้อมูลอ้างอิงเท่านั้น: '
        '"{title}" - "{excerpt}" เจ้าหน้าที่ต้องยืนยันขั้นตอนถัดไป'
    ),
    reference_reason=(
        'ข้อมูลอ้างอิงจากเอกสารที่อ้างถึง ยกมาเพื่ออ้างอิงเท่านั้น: "{title}" - "{excerpt}" '
        "เจ้าหน้าที่ต้องยืนยันขั้นตอนถัดไป"
    ),
    risk_flags="สัญญาณความเสี่ยงที่พบ: {flags}",
    no_risk_flags="ไม่พบสัญญาณความเสี่ยง",
    mandatory_review="ต้องให้เจ้าหน้าที่ตรวจสอบก่อนตอบลูกค้า",
    optional_review="ไม่เข้าเงื่อนไขที่ต้องให้เจ้าหน้าที่ตรวจสอบ",
)

_TEMPLATES: dict[str, _LanguageTemplates] = {
    LANGUAGE_ENGLISH: _ENGLISH,
    LANGUAGE_THAI: _THAI,
}


def _reference_material(snippet: GuidanceSnippet) -> dict[str, str]:
    """Sanitised, bounded quotation fields for one cited Guidance_Snippet.

    The `title` is cut to 100 characters and one `text` excerpt to 200 characters at a word
    boundary, both with control characters removed and whitespace runs collapsed, so
    untrusted guidance reaches output as a bounded quotation and never wholesale
    (Requirement 10.9).
    """
    return {
        "title": _bound(snippet.title, REFERENCE_TITLE_CHARS),
        "excerpt": _bound(snippet.text, REFERENCE_EXCERPT_CHARS),
    }


def _disclose_risk_flags(
    note: str,
    templates: _LanguageTemplates,
    selected_classification: SelectedClassification,
) -> str:
    """End `note` with the raised Risk_Flags and the mandatory-review statement.

    The budget is spent in reverse importance order -- the mandatory-review statement
    first, then the Risk_Flag list, then the template note -- so the notes always *end*
    with the disclosure instead of losing it to the 1,000-character bound
    (Requirements 10.10, 10.13). Risk_Flag names are internal identifiers and are emitted
    verbatim in both languages.
    """
    flags = selected_classification.risk_flags
    flag_sentence = (
        templates.risk_flags.format(flags=", ".join(flags))
        if flags
        else templates.no_risk_flags
    )
    review_sentence = (
        templates.mandatory_review
        if selected_classification.mandatory_review
        else templates.optional_review
    )
    review_sentence = _bound(review_sentence, MAX_TEXT_FIELD_CHARS)
    flag_sentence = _bound(
        flag_sentence, MAX_TEXT_FIELD_CHARS - len(review_sentence) - 1
    )
    suffix = f"{flag_sentence} {review_sentence}".strip()
    base = _bound(note, MAX_TEXT_FIELD_CHARS - len(suffix) - 1)
    return f"{base} {suffix}".strip()


def template_response_text(
    claim: ClaimMessage,
    selected_classification: SelectedClassification,
    cited_guidance: GuidanceMatch | None,
) -> GeminiResponseText:
    """Build the deterministic response text for one claim.

    This is the fallback every failed, unavailable or mis-citing Gemini call lands on, and
    the only path when no credential exists (Requirements 10.3, 10.4). It reads no network
    and no clock, so the same claim, selection and citation always produce the same text.

    An absent citation short-circuits to the Reserved_Type template whatever type was
    selected (Requirement 10.12); a selected type with no template entry, and a cited
    `doc_id` with no bundled reason, are described from the cited snippet as quoted
    reference material (Requirements 10.9, 10.11). The bundled reason table is consulted
    only on the mapped-type path, so a canned claim-specific sentence never accompanies a
    type it was not written for.
    """
    templates = _TEMPLATES[response_language(claim.message)]
    request_type = selected_classification.request_type

    if cited_guidance is None:
        relevant_guidance: list[RelevantGuidance] = []
        action = templates.actions[RESERVED_TYPE]
        note = templates.review_notes[RESERVED_TYPE]
    else:
        snippet = cited_guidance.snippet
        reference = _reference_material(snippet)
        # `actions` and `review_notes` are keyed on the same five literal type names, so one
        # lookup decides whether this type has a template entry at all.
        template_action = templates.actions.get(request_type)
        has_template_entry = template_action is not None
        action = template_action or templates.reference_action.format(**reference)
        note = templates.review_notes.get(request_type) or templates.reference_note.format(
            **reference
        )
        # A bundled reason is a claim-specific assertion that was written for the type it
        # belongs to -- "Mentions neck pain and legal threat." for
        # `third_party_injury_escalation`, for instance -- so reusing it under a different
        # derived type emits facts the claim may not contain. It is therefore read only on
        # the path where the selected type is one of the five mapped literal names; a type
        # with no template entry falls back to the neutral quoted reference material even
        # when the cited `doc_id` happens to sit in the bundled table (Requirement 10.11).
        bundled_reason = templates.reasons.get(snippet.doc_id) if has_template_entry else None
        reason = bundled_reason or templates.reference_reason.format(**reference)
        relevant_guidance = [
            RelevantGuidance(
                doc_id=snippet.doc_id,
                reason=_bound(reason, MAX_REASON_CHARS),
            )
        ]

    return GeminiResponseText(
        relevant_guidance=relevant_guidance,
        recommended_next_action=_bound(action, MAX_TEXT_FIELD_CHARS),
        human_review_notes=_disclose_risk_flags(note, templates, selected_classification),
    )


def _expected_citations(cited_guidance: GuidanceMatch | None) -> list[str]:
    """The `doc_id` values Gemini is allowed to cite: the one cited match, or none.

    Step 4 hands step 5 at most one match, so this list is empty or a single element and
    the ordered comparison below is exact rather than a set containment check
    (Requirement 10.2).
    """
    return [] if cited_guidance is None else [cited_guidance.snippet.doc_id]


def _accept(drafted: object, cited_guidance: GuidanceMatch | None) -> GeminiResponseText:
    """Re-validate one Gemini draft and re-check its citations, or raise.

    The citation echo is checked here as well as inside `GeminiService.write_response`,
    because step 5 owns the citation check and must hold whatever client it is handed --
    including a test double or a future client that skips its own check. The schema is
    re-validated through `model_dump` because Pydantic accepts an existing model instance
    without revalidating it, so a draft built with `model_construct` could otherwise carry
    text outside the 1-1,000 character bound into output (Requirement 10.13).
    """
    verified = GeminiResponseText.model_validate(
        drafted.model_dump()
        if isinstance(drafted, GeminiResponseText)
        else drafted
    )
    returned = [entry.doc_id for entry in verified.relevant_guidance]
    if returned != _expected_citations(cited_guidance):
        raise ValueError("Gemini cited guidance that was not retrieved.")
    return verified


def _with_response_unavailable(
    selected_classification: SelectedClassification,
) -> SelectedClassification:
    """A copy of the selection carrying `gemini_response_unavailable`, for template rendering.

    Where this flag belongs is the whole question. Risk_Flags live on
    `SelectedClassification`, which step 4 produces and step 5 only reads, and the failure
    being reported happens *inside* step 5 -- after step 4 has finished. Three seams were
    available and two are wrong:

    * Adding a field or a mutation to the `SelectedClassification` the pipeline passes along
      would let step 5 write into step 4's output. Step 6 reads that same value to score
      confidence and step 8 reads its booleans, so a step-6 write would make the selection
      mean different things before and after step 5 and would put step 5 upstream of itself.
    * Returning the flag alongside the text would change `write_response_text`'s return type
      and force step 8 to learn a second disclosure path, when `human_review_notes` already
      carries every other Risk_Flag.

    So the flag is added to a *local copy* used only to render the fallback text. Nothing the
    caller holds changes: the pipeline's `SelectedClassification` is untouched, its contract
    gains no field, step ordering is unchanged, and `_disclose_risk_flags` stays the single
    place any Risk_Flag is rendered. The flag reaches the caller exactly as every other
    Risk_Flag does, as `human_review_notes` text (Requirement 10.10).

    `model_copy` is used rather than reconstruction so the copy cannot drift from the original
    as fields are added, and the flag is appended once even if it is somehow already present.
    """
    flags = selected_classification.risk_flags
    if GEMINI_RESPONSE_UNAVAILABLE in flags:
        return selected_classification
    return selected_classification.model_copy(
        update={"risk_flags": [*flags, GEMINI_RESPONSE_UNAVAILABLE]}
    )


def write_response_text(
    claim: ClaimMessage,
    selected_classification: SelectedClassification,
    cited_guidance: GuidanceMatch | None,
    gemini: "GeminiService",
) -> GeminiResponseText:
    """Step 5: write the two text fields with Gemini when possible, templates otherwise.

    Exactly one Gemini response-writing call is attempted per claim, and only when a
    credential exists; the 20-second bound lives in `GeminiService.write_response`, applied
    both as the HTTP timeout and as a wall-clock guard (Requirements 10.1, 10.14). There is
    no retry: a second attempt would double the worst-case latency of a batch for an
    outcome the templates already cover.

    The draft is taken whole or not at all. An error, a timeout, empty text, a schema
    failure, or a `doc_id` citation set that differs from the cited `doc_id` values under
    ordered comparison discards *everything* the model returned, and the deterministic
    templates supply all three fields (Requirements 10.2, 10.3). Nothing is merged: keeping
    Gemini's prose alongside a template citation, or vice versa, would emit text describing
    a document the citation does not name. The all-or-nothing rule is unchanged by the flag
    below -- the discard still happens first and takes the whole draft with it; only the
    template text the caller receives gains one more disclosed Risk_Flag.

    A discarded draft is no longer silent. The templates read as a complete answer, so
    without a Risk_Flag nothing in the output records that Gemini was asked and could not
    answer; the fallback text therefore carries `gemini_response_unavailable`, and one
    WARNING naming the failure class is logged for the operator.

    `Exception` is caught deliberately broadly. Every failure mode of this optional step is
    a reason to fall back, so enumerating client exception types would only risk a new one
    escaping and failing the whole claim. `BaseException` is left uncaught so
    `KeyboardInterrupt` and `SystemExit` still stop the process.

    `gemini` is used through `available` and `write_response` only, so any object with that
    pair -- the real service or a test double -- works here (Requirement 16.1).
    """
    template = template_response_text(claim, selected_classification, cited_guidance)
    if not getattr(gemini, "available", False):
        return template  # No credential: the templates are the whole step (Req 10.4).
    try:
        drafted = gemini.write_response(
            claim,
            selected_classification,
            cited_guidance,
            response_language=response_language(claim.message),
        )
        return _accept(drafted, cited_guidance)
    except Exception as error:
        # `model` is read through `getattr` because the client is duck-typed: an injected
        # double need not carry one (Requirement 16.1).
        log_gemini_failure(
            logger, OPERATION_RESPONSE, error, getattr(gemini, "model", None)
        )
        return template_response_text(
            claim, _with_response_unavailable(selected_classification), cited_guidance
        )
