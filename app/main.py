from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

from fastapi import Body, Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, TypeAdapter, ValidationError

from app.classify import classify_and_select_guidance
from app.confidence import calculate_confidence
from app.gemini import GeminiService
from app.models import (
    ClaimMessage,
    GeminiCheckReport,
    GuidancePreparationReport,
    GuidanceSnippet,
    TriageResponse,
)
from app.nlp import Embedder, MultilingualEmbedder
from app.output import format_triage_result
from app.response_writer import write_response_text
from app.retrieval import GuidanceIndex, GuidanceIndexCache, embed_guidance
from app.taxonomy import derive_available_classifications


ROOT = Path(__file__).resolve().parent.parent

MAX_FILE_BYTES = 1_000_000
MIN_ITEMS = 1
MAX_ITEMS = 100
CSV_HEADERS = ["claim_id", "message"]

# Input names used in every validation failure detail (Requirement 7.16).
CLAIMS_CSV = "Claims CSV"
CLAIMS_ARRAY = "Claims array"
GUIDANCE_FILE = "Guidance file"

T = TypeVar("T", bound=BaseModel)

app = FastAPI(
    title="Claims Triage Assistant",
    version="0.1.0",
    description="Synthetic-data prototype for structured claims triage.",
)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@lru_cache
def get_pipeline() -> TriagePipeline:
    return TriagePipeline()


def _pipeline_for_request(
    pipeline: TriagePipeline,
    api_key: str | None,
) -> TriagePipeline:
    if not api_key or not api_key.strip():
        return pipeline
    cleaned = api_key.strip()
    if len(cleaned) > 500:
        raise HTTPException(status_code=400, detail="Gemini API key is too long.")
    return pipeline.with_api_key(cleaned)


class TriagePipeline:
    """The whole seven-step flow, as two adjacent orchestration methods.

    The Embedder, Guidance_Index cache and Gemini client are all injectable and all
    default to values that work over the bundled Knowledge_Base with no arguments supplied
    (Requirement 6.11). `MultilingualEmbedder` loads lazily, so constructing a pipeline
    downloads nothing and a rejected request stays free of model work.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        index_cache: GuidanceIndexCache | None = None,
        gemini: GeminiService | None = None,
    ) -> None:
        # Tested with `is None`, not truthiness: an empty GuidanceIndexCache has len() 0
        # and is therefore falsy, so `index_cache or ...` would silently discard an
        # injected cache and load the real Embedder.
        if index_cache is None:
            index_cache = GuidanceIndexCache(
                MultilingualEmbedder() if embedder is None else embedder
            )
        self.index_cache = index_cache
        self.embedder = self.index_cache.embedder
        self.gemini = GeminiService() if gemini is None else gemini

    def with_api_key(self, api_key: str) -> "TriagePipeline":
        """Reuse the loaded Embedder and cached guidance with a request-scoped Gemini client.

        The Session_Key reaches only the new `GeminiService` and dies with the request
        (Requirement 10.15); the process-wide pipeline returned by `get_pipeline` never
        sees it.
        """
        return TriagePipeline(
            index_cache=self.index_cache,
            gemini=GeminiService(api_key=api_key),
        )

    # Batch_Orchestrator — steps 1 to 3, and the only loop in either orchestrator.
    def run_batch(
        self,
        claim_source: ClaimSource,
        guidance_source: GuidanceSource = None,
    ) -> list[TriageResponse]:
        """Triage one batch: validate, embed, derive the taxonomy, then one claim at a time.

        The steps run in this order, so a validation failure raises before any Embedder,
        Guidance_Index, Gemini or Claim_Orchestrator call happens and leaves the cached
        index set untouched (Requirements 6.9, 6.12).
        """
        # Step 1: validate both inputs before any local or remote model work.
        validated_claims, validated_guidance = validate_inputs(
            claim_source, guidance_source
        )
        # Step 2: embed guidance into a Chroma cosine index.
        guidance_index = embed_guidance(validated_guidance, self.index_cache)
        # Step 3: derive the available classifications from the guidance titles.
        available_classifications = derive_available_classifications(validated_guidance)
        return [
            self.triage_claim(claim, guidance_index, available_classifications)
            for claim in validated_claims
        ]

    # Claim_Orchestrator — steps 4 to 7, one claim.
    def triage_claim(
        self,
        claim: ClaimMessage,
        guidance_index: GuidanceIndex,
        available_classifications: list[str],
    ) -> TriageResponse:
        """Triage exactly one claim, testable without the Batch_Orchestrator (Req 6.3).

        The injected Gemini client is reached through `self`, which is what lets this method
        take exactly the three parameters Requirement 6 criterion 3 names.
        """
        # Step 4: classify and select matching guidance, then apply urgency rules (step 4.1).
        (
            guidance_matches,
            selected_classification,
            selected_guidance,
        ) = classify_and_select_guidance(
            claim, guidance_index, available_classifications, self.gemini
        )
        # Step 5: write the next action and review notes with Gemini, or with templates.
        response_text = write_response_text(
            claim, selected_classification, selected_guidance, self.gemini
        )
        # Step 6: report the top vector score as confidence.
        confidence = calculate_confidence(selected_classification, guidance_matches)
        # Step 7: format the seven-key triage result.
        triage_result = format_triage_result(
            claim, selected_classification, selected_guidance, response_text, confidence
        )
        return triage_result


@dataclass(frozen=True)
class UploadedFile:
    """One uploaded file already read into memory, so step 1 needs no await."""

    filename: str
    content: bytes


@dataclass(frozen=True)
class _Location:
    """How one failing element is addressed: a CSV data row number or an array index."""

    kind: str
    offset: int

    def of(self, position: int) -> str:
        return f"{self.kind} {position + self.offset}"


CSV_ROW = _Location("data row", 1)  # data rows are numbered from 1, below the header
JSON_INDEX = _Location("index", 0)  # JSON array indexes are zero-based

# Claim input is either an already-parsed JSON body or an uploaded CSV file; guidance input
# is either absent (bundled Knowledge_Base) or an uploaded JSON file.
ClaimSource = list[ClaimMessage] | list[dict[str, Any]] | UploadedFile
GuidanceSource = UploadedFile | None


def _reject(
    status_code: int,
    label: str,
    rule: str,
    where: str | None = None,
) -> HTTPException:
    """One failure naming the failing input, the violated rule and the location (7.16)."""
    location = f" {where}" if where else ""
    return HTTPException(status_code=status_code, detail=f"{label}{location}: {rule}.")


def _field_rule(exc: ValidationError, model: type[BaseModel]) -> str:
    """Turn the first Pydantic error into one rule sentence naming the field (7.4)."""
    error = exc.errors()[0]
    field = ".".join(str(part) for part in error["loc"]) or "value"
    expected = ", ".join(model.model_fields)
    if error["type"] == "extra_forbidden":
        return f"unexpected field '{field}'; expected exactly the fields {expected}"
    return f"field '{field}' is invalid: {error['msg']}"


def _validate_item(
    raw: Any,
    model: type[T],
    label: str,
    location: _Location,
    position: int,
) -> T:
    """Validate one element, so the reported location is exact (7.3, 7.4, 7.8, 7.16)."""
    if isinstance(raw, model):
        return raw
    if not isinstance(raw, dict):
        raise _reject(422, label, "each element must be an object", location.of(position))
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise _reject(
            422, label, _field_rule(exc, model), location.of(position)
        ) from exc


def _require_suffix(upload: UploadedFile, suffix: str, label: str) -> None:
    if Path(upload.filename).suffix.casefold() != suffix:
        raise _reject(400, label, f"the uploaded file must be a {suffix} file")


def _require_size(upload: UploadedFile, label: str) -> None:
    if len(upload.content) > MAX_FILE_BYTES:
        raise _reject(413, label, f"the file exceeds the {MAX_FILE_BYTES}-byte limit")


def _decode_utf8(upload: UploadedFile, label: str) -> str:
    try:
        # utf-8-sig ignores an optional byte order mark (Requirement 7.5).
        return upload.content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise _reject(
            422,
            label,
            "the file must be UTF-8 encoded, with an optional byte order mark",
        ) from exc


def _require_two_values(row: dict[Any, Any], position: int) -> None:
    if None in row or any(value is None for value in row.values()):
        raise _reject(
            422,
            CLAIMS_CSV,
            f"each data row must hold exactly {len(CSV_HEADERS)} values "
            f"for {','.join(CSV_HEADERS)}",
            CSV_ROW.of(position),
        )


def _parse_claims_csv(upload: UploadedFile) -> list[ClaimMessage]:
    """Step 1 helper for CSV claim input (Requirements 7.5, 7.16, 6.13)."""
    _require_suffix(upload, ".csv", CLAIMS_CSV)
    _require_size(upload, CLAIMS_CSV)
    reader = csv.DictReader(io.StringIO(_decode_utf8(upload, CLAIMS_CSV), newline=""))
    if reader.fieldnames != CSV_HEADERS:
        raise _reject(
            422,
            CLAIMS_CSV,
            f"the first row must be exactly {','.join(CSV_HEADERS)} in that order",
        )
    claims: list[ClaimMessage] = []
    try:
        rows = list(enumerate(reader))
    except csv.Error as exc:
        raise _reject(422, CLAIMS_CSV, "the file must be well-formed CSV") from exc
    for position, row in rows:
        _require_two_values(row, position)
        claims.append(_validate_item(row, ClaimMessage, CLAIMS_CSV, CSV_ROW, position))
    return claims


def _parse_json_upload(upload: UploadedFile, model: type[T], label: str) -> list[T]:
    """Step 1 helper for uploaded JSON input (Requirements 7.8, 7.16, 6.13)."""
    _require_suffix(upload, ".json", label)
    _require_size(upload, label)
    try:
        raw = json.loads(_decode_utf8(upload, label))
    except json.JSONDecodeError as exc:
        raise _reject(422, label, "the file must hold valid JSON") from exc
    if not isinstance(raw, list):
        raise _reject(422, label, "the top-level JSON value must be an array")
    return [
        _validate_item(element, model, label, JSON_INDEX, position)
        for position, element in enumerate(raw)
    ]


def _validate_batch(
    items: list[T],
    id_field: str,
    label: str,
    location: _Location = JSON_INDEX,
) -> None:
    """Batch-level rules: count bounds and unique ids (Requirements 7.6, 7.7, 7.9, 1.9)."""
    if len(items) < MIN_ITEMS:
        raise _reject(400, label, f"must hold at least {MIN_ITEMS} item")
    if len(items) > MAX_ITEMS:
        raise _reject(400, label, f"must hold at most {MAX_ITEMS} items")
    first_seen: dict[str, int] = {}
    for position, item in enumerate(items):
        value = getattr(item, id_field)
        if value in first_seen:
            raise _reject(
                400,
                label,
                f"duplicate {id_field} '{value}', first seen at "
                f"{location.of(first_seen[value])}",
                location.of(position),
            )
        first_seen[value] = position


def load_bundled_guidance() -> list[GuidanceSnippet]:
    """The bundled Guidance_Snippets used when no guidance file is supplied (7.14)."""
    raw = json.loads((ROOT / "data" / "guidance.json").read_text(encoding="utf-8"))
    return TypeAdapter(list[GuidanceSnippet]).validate_python(raw)


def _validate_claim_input(claim_source: ClaimSource) -> list[ClaimMessage]:
    if isinstance(claim_source, UploadedFile):
        csv_claims = _parse_claims_csv(claim_source)
        _validate_batch(csv_claims, "claim_id", CLAIMS_CSV, CSV_ROW)
        return csv_claims
    claims = [
        _validate_item(item, ClaimMessage, CLAIMS_ARRAY, JSON_INDEX, position)
        for position, item in enumerate(claim_source)
    ]
    _validate_batch(claims, "claim_id", CLAIMS_ARRAY, JSON_INDEX)
    return claims


def _validate_guidance_input(guidance_source: GuidanceSource) -> list[GuidanceSnippet]:
    # No guidance file, or one with an empty filename, means the bundled Knowledge_Base
    # and is not a guidance validation failure (Requirement 7.14).
    if guidance_source is None or not guidance_source.filename.strip():
        return load_bundled_guidance()
    guidance = _parse_json_upload(guidance_source, GuidanceSnippet, GUIDANCE_FILE)
    _validate_batch(guidance, "doc_id", GUIDANCE_FILE, JSON_INDEX)
    return guidance


def validate_inputs(  # Step 1
    claim_source: ClaimSource,
    guidance_source: GuidanceSource = None,
) -> tuple[list[ClaimMessage], list[GuidanceSnippet]]:
    """Validate claim input to completion, then guidance input.

    Claim input is finished before guidance input is touched, so a request with two
    faults always reports the claim fault (Requirement 7.15). The first failing check
    raises one HTTPException naming the input, the rule and the CSV data row number or
    JSON array index (Requirement 7.16). Nothing here calls the Embedder, the
    Guidance_Index or Gemini, so a rejected request costs no model work
    (Requirements 7.1, 7.13, 1.9).
    """
    validated_claims = _validate_claim_input(claim_source)
    validated_guidance = _validate_guidance_input(guidance_source)
    return validated_claims, validated_guidance


def prepare_guidance(
    guidance_source: GuidanceSource,
    cache: GuidanceIndexCache,
) -> GuidancePreparationReport:
    """The work behind the Guidance_Preparation_Endpoint: no claim is processed.

    This is the only place the derived taxonomy is reported, which is what keeps every
    triage response a bare array of Triage_Results with no added key (Requirements 3.10,
    8.7, 13.4). It reuses the step 1 guidance validator and the step 2 cache, so a
    zero-snippet or malformed upload is rejected before any embedding happens
    (Requirement 1.9), and `get_or_build` is called directly so the returned
    Guidance_Step_Report belongs to this call rather than to whichever batch touched the
    index last.
    """
    validated_guidance = _validate_guidance_input(guidance_source)
    guidance_index, guidance_step = cache.get_or_build(validated_guidance)
    return GuidancePreparationReport(
        available_classifications=derive_available_classifications(validated_guidance),
        guidance_step=guidance_step,
        near_duplicate_pairs=guidance_index.near_duplicate_pairs(),
    )


async def _read_upload(upload: UploadFile) -> UploadedFile:
    """Read one byte past the limit, so the size rule can fail without a full read."""
    return UploadedFile(
        filename=upload.filename or "",
        content=await upload.read(MAX_FILE_BYTES + 1),
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/sample-claims", response_model=list[ClaimMessage])
def sample_claims() -> list[ClaimMessage]:
    raw = json.loads((ROOT / "data" / "claims.json").read_text(encoding="utf-8"))
    return TypeAdapter(list[ClaimMessage]).validate_python(raw)


@app.get("/api/templates/claims.csv", include_in_schema=False)
def claims_template() -> Response:
    claims = sample_claims()
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=["claim_id", "message"])
    writer.writeheader()
    writer.writerows(claim.model_dump() for claim in claims)
    return Response(
        content="\ufeff" + output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="claims-template.csv"'},
    )


@app.get("/api/templates/guidance.json", include_in_schema=False)
def guidance_template() -> Response:
    content = (ROOT / "data" / "guidance.json").read_text(encoding="utf-8")
    return Response(
        content=content,
        media_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="guidance-template.json"'
        },
    )


# Every route below resolves the Session_Key, resolves the pipeline, and calls one
# orchestration entry point. None of them classifies, retrieves, scores confidence or
# writes response text (Requirement 6.10). The failure status codes are produced by the
# step 1 validators: 400 for a batch-level rule or an unsupported file type, 413 for a file
# over the byte limit, 422 for an encoding, parse, CSV-header or per-field schema failure
# (Requirements 7.10, 7.11, 7.12). `request_type` reaches the OpenAPI schema through
# `TriageResponse.request_type`, which is the constrained `TypeSlug` string and carries no
# enum, dynamic or otherwise (Requirement 14.8).
_VALIDATION_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"description": "A batch-level rule failed, or the file type is unsupported."},
    413: {"description": f"An uploaded file exceeds {MAX_FILE_BYTES} bytes."},
    422: {"description": "An encoding, parse, header or per-field schema check failed."},
}


@app.post(
    "/api/triage",
    response_model=list[TriageResponse],
    responses=_VALIDATION_RESPONSES,
)
def triage(
    claims: list[ClaimMessage] = Body(...),
    pipeline: TriagePipeline = Depends(get_pipeline),
    x_gemini_api_key: str | None = Header(default=None),
) -> list[TriageResponse]:
    """One Triage_Result per input claim, in input order, as a bare array (13.4, 13.5)."""
    request_pipeline = _pipeline_for_request(pipeline, x_gemini_api_key)
    return request_pipeline.run_batch(claims)


@app.post(
    "/api/triage/upload",
    response_model=list[TriageResponse],
    responses=_VALIDATION_RESPONSES,
)
async def triage_upload(
    claims_file: UploadFile = File(...),
    guidance_file: UploadFile | None = File(default=None),
    pipeline: TriagePipeline = Depends(get_pipeline),
    x_gemini_api_key: str | None = Header(default=None),
) -> list[TriageResponse]:
    """The same bare array for a claims CSV plus an optional guidance JSON (13.4, 13.10)."""
    claim_source = await _read_upload(claims_file)
    guidance_source = None if guidance_file is None else await _read_upload(guidance_file)
    request_pipeline = _pipeline_for_request(pipeline, x_gemini_api_key)
    return request_pipeline.run_batch(claim_source, guidance_source)


@app.post(
    "/api/guidance/prepare",
    response_model=GuidancePreparationReport,
    responses=_VALIDATION_RESPONSES,
)
async def prepare_guidance_endpoint(
    guidance_file: UploadFile | None = File(default=None),
    pipeline: TriagePipeline = Depends(get_pipeline),
) -> GuidancePreparationReport:
    """The Guidance_Preparation_Endpoint: report the taxonomy, process no claims (8.7).

    No claim input is accepted and no Gemini call is made, so no Session_Key is read here.
    """
    guidance_source = None if guidance_file is None else await _read_upload(guidance_file)
    return prepare_guidance(guidance_source, pipeline.index_cache)


@app.post(
    "/api/gemini/check",
    response_model=GeminiCheckReport,
    responses={400: {"description": "The supplied Session_Key is malformed."}},
)
def check_gemini_credential(
    pipeline: TriagePipeline = Depends(get_pipeline),
    x_gemini_api_key: str | None = Header(default=None),
) -> GeminiCheckReport:
    """Answer "is this Gemini credential working?" with one minimal probe call.

    No claim data and no guidance data are accepted or processed. The Session_Key is
    resolved exactly as the triage routes resolve it, so a supplied key is the one tested
    and the configured environment credential is tested otherwise. A failed probe is still
    a successful answer, so it returns 200 with `ok: false`; only a malformed request (an
    over-long Session_Key, rejected by `_pipeline_for_request`) is a 400. The probe itself
    lives on `GeminiService`, so this route only resolves and calls (Requirement 6.10).
    """
    request_pipeline = _pipeline_for_request(pipeline, x_gemini_api_key)
    return request_pipeline.gemini.check_credential()
