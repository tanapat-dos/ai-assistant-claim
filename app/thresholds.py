"""Every tuned constant used by the triage pipeline, in one place.

All values below are prototype heuristics carried over from the current implementation.
None of them is statistically calibrated, and the modules that read them repeat that
statement in a comment at the point of use.
"""

from __future__ import annotations

RESERVED_TYPE = "unknown"                    # Requirement 1.5 Reserved_Type
MAX_SLUG_LENGTH = 100                        # Requirement 2.6 / 14.1
MAX_TITLE_CHARS_FOR_SLUG = 300               # Requirement 2.1

MARGIN_THRESHOLD = 0.03
RETRIEVAL_SCORE_THRESHOLD = 0.60
GEMINI_FALLBACK_CONFIDENCE = 0.60            # from app/pipeline.py Gemini fallback confidence

GUIDANCE_TOP_K = 3                           # Requirement 5.1 min(3, snippet_count)
NEAR_DUPLICATE_SIMILARITY = 0.95             # cosine similarity
MAX_CACHED_INDEXES = 8                       # Requirement 8.5
THAI_CHARACTER_THRESHOLD = 3                 # from app/pipeline.py _response_language
GEMINI_CLASSIFY_TIMEOUT_SECONDS = 10         # Requirement 5.12
GEMINI_WRITE_TIMEOUT_SECONDS = 20            # Requirement 10.14
# Credential probe bound: the same 10 seconds as classification, because the probe is one
# trivial generate_content call and a credential that cannot answer that within the
# classification bound cannot serve triage either (Requirement 15.5).
GEMINI_CHECK_TIMEOUT_SECONDS = 10
