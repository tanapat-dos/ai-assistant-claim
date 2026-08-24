"""Small Gemini adapter used by the triage pipeline.

Gemini has two jobs:
1. choose one value from the runtime classification list when retrieval abstains;
2. write the recommended action and human-review notes from the claim and cited guidance.

Both jobs use the Interactions API and plain text. The pipeline still validates the
classification against its taxonomy and falls back to deterministic templates if a call
or response is unusable.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Sequence

from .models import (
    ClaimMessage,
    GeminiCheckReport,
    GeminiResponseText,
    GuidanceMatch,
    RelevantGuidance,
    SelectedClassification,
)

logger = logging.getLogger(__name__)

OPERATION_CLASSIFICATION = "classification"
OPERATION_RESPONSE = "response"
OPERATION_CHECK = "check"

PROBE_PROMPT = "Reply with only the word ok."
PROBE_MAX_OUTPUT_TOKENS = 16

CHECK_NOT_CONFIGURED = (
    "No Gemini credential is configured, so no call was attempted. Triage runs on the "
    "local embedding model with template response text."
)
CHECK_OK = "The credential works: the configured model answered an Interactions API probe."
CHECK_REJECTED = "Gemini rejected the credential. Check the key and its API access."
CHECK_MODEL_NOT_FOUND = (
    "The credential was accepted, but the configured model was not found or is not "
    "accessible to it. Check the configured model name."
)
CHECK_STRUCTURED_OUTPUT_UNSUPPORTED = (
    "The configured model returned no usable text response."
)
CHECK_TIMED_OUT = "The Gemini probe timed out."
CHECK_FAILED = "The probe call failed, so Gemini is not usable with this configuration."


class StructuredOutputUnsupported(RuntimeError):
    """Compatibility name for an empty or unusable Gemini text response."""


def _api_error_fields(error: BaseException) -> str:
    try:
        from google.genai import errors
    except ImportError:
        return ""
    if not isinstance(error, errors.APIError):
        return ""
    return f" code={error.code} status={error.status}"


def log_gemini_failure(
    target: logging.Logger,
    operation: str,
    error: BaseException,
    model: str | None = None,
) -> None:
    """Log the failure type without logging credentials, prompts, or upstream text."""
    target.warning(
        "Gemini %s call failed: exception=%s%s, model=%s",
        operation,
        type(error).__name__,
        _api_error_fields(error),
        model or "unknown",
    )


def _check_failure_detail(error: BaseException) -> str:
    if isinstance(error, StructuredOutputUnsupported):
        return CHECK_STRUCTURED_OUTPUT_UNSUPPORTED
    if isinstance(error, TimeoutError):
        return CHECK_TIMED_OUT

    from google.genai import errors

    code = getattr(error, "code", None) if isinstance(error, errors.APIError) else None
    if code in {400, 401, 403}:
        return CHECK_REJECTED
    if code == 404:
        return CHECK_MODEL_NOT_FOUND
    return CHECK_FAILED


class GeminiService:
    """Request-scoped Gemini client with two simple text interactions."""

    def __init__(self, api_key: str | None = None) -> None:
        self.client = None
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

        api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not api_key and not project:
            return

        from google import genai

        if project:
            self.client = genai.Client(
                vertexai=True,
                project=project,
                location=os.getenv("GOOGLE_CLOUD_LOCATION", "asia-southeast1"),
            )
        else:
            self.client = genai.Client(api_key=api_key)

    @property
    def available(self) -> bool:
        return self.client is not None

    def __repr__(self) -> str:
        return f"GeminiService(model={self.model!r}, available={self.available})"

    def close(self) -> None:
        self.client = None

    def _interact(self, prompt: str) -> str:
        interaction = self._require_client().interactions.create(
            model=self.model,
            input=prompt,
        )
        text = interaction.output_text
        if not text or not text.strip():
            raise StructuredOutputUnsupported("Gemini returned no usable text.")
        return text.strip()

    def classify(
        self,
        claim: ClaimMessage,
        available_classifications: Sequence[str],
    ) -> str:
        """Return only Gemini's proposed classification string."""
        allowed = ", ".join(available_classifications)
        prompt = (
            "Classify this motor-insurance claim. Choose exactly one classification from "
            f"this list: [{allowed}]. Return only the classification string, with no "
            f"explanation or formatting.\n\nClaim message:\n{claim.message}"
        )
        return self._interact(prompt)

    def write_response(
        self,
        claim: ClaimMessage,
        selection: SelectedClassification,
        cited_guidance: GuidanceMatch | None,
        response_language: str = "en",
    ) -> GeminiResponseText:
        """Generate the two prose fields as a JSON string list."""
        language = "Thai" if response_language == "th" else "English"
        if cited_guidance is None:
            guidance_text = "No guidance snippet was confidently selected."
        else:
            snippet = cited_guidance.snippet
            guidance_text = (
                f"Title: {snippet.title}\n"
                f"Text: {snippet.text}"
            )

        prompt = (
            "Create a recommended_next_action and human_review_notes for this "
            "motor-insurance claim. Base both fields on the claim, classification, "
            "urgency, and guidance text below. Do not decide coverage or liability. "
            f"Write in {language}. Return only a valid JSON list of two strings in this "
            "order: [recommended_next_action, human_review_notes].\n\n"
            f"Claim message:\n{claim.message}\n\n"
            f"Classification: {selection.request_type}\n"
            f"Urgency: {selection.urgency}\n\n"
            f"Guidance:\n{guidance_text}"
        )
        values = json.loads(self._interact(prompt))
        if (
            not isinstance(values, list)
            or len(values) != 2
            or not all(isinstance(value, str) and value.strip() for value in values)
        ):
            raise ValueError("Gemini must return a JSON list containing two strings.")

        relevant_guidance = []
        if cited_guidance is not None:
            relevant_guidance = [
                RelevantGuidance(
                    doc_id=cited_guidance.snippet.doc_id,
                    reason="The response was generated from this guidance document.",
                )
            ]

        return GeminiResponseText(
            relevant_guidance=relevant_guidance,
            recommended_next_action=values[0].strip(),
            human_review_notes=values[1].strip(),
        )

    def check_credential(self) -> GeminiCheckReport:
        if self.client is None:
            return GeminiCheckReport(
                configured=False,
                model=self.model,
                ok=False,
                detail=CHECK_NOT_CONFIGURED,
            )
        try:
            self._interact(PROBE_PROMPT)
        except Exception as error:
            log_gemini_failure(logger, OPERATION_CHECK, error, self.model)
            return GeminiCheckReport(
                configured=True,
                model=self.model,
                ok=False,
                detail=_check_failure_detail(error),
            )
        return GeminiCheckReport(
            configured=True,
            model=self.model,
            ok=True,
            detail=CHECK_OK,
        )

    def _require_client(self):
        if self.client is None:
            raise RuntimeError("Gemini is not configured.")
        return self.client
