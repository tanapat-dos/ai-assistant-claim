"""The Knowledge Base defines the classification taxonomy.

This module holds the Slug_Deriver: the pure function that turns one Guidance_Snippet
into one `request_type`. It reads exactly three inputs -- the snippet `title`, the
snippet `doc_id`, and the zero-based Knowledge_Base index -- and uses no `text`, no
embedding, no language model, and no external state, so the same Knowledge_Base content
produces byte-identical output in any process (Requirements 1.2, 2.13).

It also holds `derive_available_classifications`, the step 3 helper that walks a whole
Knowledge_Base and adds the two stages that need memory of earlier snippets:
Reserved_Type protection and deduplication. Uniqueness is a property of the taxonomy
rather than of a single title, which is why those two stages live here and not in
`derive_slug` (Requirements 2.10, 2.11).

There is no alias table and no synonym list anywhere in this module: a title maps to a
type by one normalisation rule, or it does not map at all and falls through to the
`doc_id` and index fallbacks (Requirement 3.5).
"""

from __future__ import annotations

import re

from .models import GuidanceSnippet
from .thresholds import MAX_SLUG_LENGTH, MAX_TITLE_CHARS_FOR_SLUG, RESERVED_TYPE

# The shape every derived slug satisfies: one or more Word_Character runs joined by single
# underscores, with no leading, trailing, or doubled underscore. `[^\W_]` is "a word
# character that is not an underscore", which is exactly the Word_Character definition
# (Python's `re` treats a character as a word character when `str.isalnum()` is true, or
# when it is the underscore).
SLUG_PATTERN = re.compile(r"^[^\W_]+(?:_[^\W_]+)*$", re.UNICODE)

# One maximal run of separator characters. `\W` is the complement of the word characters
# and the underscore is listed explicitly, so this matches every maximal run of characters
# for which `str.isalnum()` is false. Spaces, tabs, hyphens, en dashes, ampersands,
# slashes, and every other punctuation mark are handled by this single rule with no
# per-character special case (Requirement 2.2).
_SEPARATOR_RUN = re.compile(r"[\W_]+", re.UNICODE)

# Lowercase only the ASCII letters `A`-`Z`; every other character passes through
# unchanged, so non-ASCII Word_Characters survive with no transliteration and a Thai title
# yields a Thai slug (Requirements 2.3, 2.4).
_ASCII_LOWERCASE_TABLE = {ord(ch): ch.lower() for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}


def _normalise(value: str) -> str:
    """Stages 1 and 2: case and separator normalisation, then underscore trimming.

    Only the first `MAX_TITLE_CHARS_FOR_SLUG` characters are read, so an arbitrarily long
    input is total rather than an error (Requirement 2.1).
    """
    window = value[:MAX_TITLE_CHARS_FOR_SLUG]
    lowered = window.translate(_ASCII_LOWERCASE_TABLE)
    return _SEPARATOR_RUN.sub("_", lowered).strip("_")


def _truncate_to(value: str, limit: int) -> str:
    """Cut `value` down to at most `limit` characters on an underscore boundary.

    Cut at the last underscore at or before character `limit`, keep exactly `limit`
    characters when that window holds no underscore, then strip any trailing underscore
    (Requirement 2.6). The suffix stages reuse this with a smaller limit so that
    `base_suffix` still fits inside `MAX_SLUG_LENGTH` (Requirement 2.12).
    """
    if len(value) <= limit:
        return value
    window = value[:limit]
    last_underscore = window.rfind("_")
    if last_underscore != -1:
        window = window[:last_underscore]
    return window.rstrip("_")


def _truncate(value: str) -> str:
    """Stage 5: keep the value within `MAX_SLUG_LENGTH` characters."""
    return _truncate_to(value, MAX_SLUG_LENGTH)


def derive_slug(title: str, doc_id: str, index: int) -> str:
    """Derive one `request_type` from exactly `title`, `doc_id`, and `index`.

    The stages run in a fixed order, and the three inputs are layered in a fixed
    precedence: the title is used first, the `doc_id` only when title normalisation
    yields an empty string, and the index only when the `doc_id` fallback is also empty
    (Requirements 1.3, 2.5, 2.7, 2.8, 2.9).

    Uniqueness is a property of the taxonomy rather than of a single title, so
    Reserved_Type protection and deduplication live in the collection-level helper and
    not here.
    """
    # Stages 1 and 2: normalise and trim the title.
    slug = _normalise(title)

    # Stage 3: `doc_id` fallback for a title that holds no Word_Character.
    if not slug:
        slug = _normalise(doc_id)

    # Stage 4: index fallback when the `doc_id` fallback is also empty.
    if not slug:
        return _truncate(f"type_{index}")

    # Stage 5: truncation.
    return _truncate(slug)


def _suffixed(base: str, used: set[str]) -> str:
    """Stages 6 and 7: append the smallest unused integer suffix greater or equal to 2.

    The base is truncated to `MAX_SLUG_LENGTH - 1 - len(suffix)` characters *before* the
    underscore and the suffix are appended, so the result is never longer than
    `MAX_SLUG_LENGTH` characters, whatever the suffix width (Requirement 2.12). Because
    truncation depends on the suffix width, the candidate is rebuilt on every attempt
    rather than derived once.
    """
    suffix = 2
    while True:
        rendered = str(suffix)
        limit = MAX_SLUG_LENGTH - 1 - len(rendered)
        candidate = f"{_truncate_to(base, limit)}_{rendered}"
        if candidate not in used:
            return candidate
        suffix += 1


def derive_available_classifications(guidance: list[GuidanceSnippet]) -> list[str]:
    """Step 3: derive the ordered taxonomy for one Knowledge_Base.

    Walks the Knowledge_Base in input order, calls the Slug_Deriver once per snippet, and
    applies the two collection-level stages that need memory of earlier snippets
    (Requirements 1.4, 1.7, 2.5, 4.1):

    6. **Reserved_Type protection** -- a base slug equal to `unknown` takes the smallest
       unused integer suffix `>= 2`, so the Reserved_Type keeps exactly one meaning
       (Requirement 2.10).
    7. **Deduplication** -- the first occurrence of a base slug is kept unchanged and each
       later occurrence takes the smallest unused integer suffix `>= 2`, in Knowledge_Base
       input order (Requirement 2.11).

    Both stages reduce to one membership test because `used` is seeded with the
    Reserved_Type: a slug is rewritten exactly when it is already claimed, whether by
    `unknown` or by an earlier snippet.

    The Reserved_Type is appended last and exactly once, so the returned list holds one
    entry per snippet plus one, every entry is unique, non-empty and at most
    `MAX_SLUG_LENGTH` characters, and every non-reserved entry traces back to exactly one
    `doc_id` by list position (Requirements 1.5, 1.6, 4.2). Step 1 validation already
    bounds the Knowledge_Base to 1-100 snippets, which is what keeps the result within the
    2-101 element bound (Requirement 1.9).

    Pure: no I/O, no embedding, no model call, so identical Knowledge_Base content yields
    byte-identical output in any process (Requirements 1.8, 2.13).
    """
    available_classifications: list[str] = []
    used: set[str] = {RESERVED_TYPE}

    for index, snippet in enumerate(guidance):
        base = derive_slug(snippet.title, snippet.doc_id, index)
        slug = base if base not in used else _suffixed(base, used)
        used.add(slug)
        available_classifications.append(slug)

    available_classifications.append(RESERVED_TYPE)
    return available_classifications
