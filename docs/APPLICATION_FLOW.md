# Application flow

This describes the implemented design. The Knowledge Base is the single source
of truth for which classifications exist: it is validated, embedded, and turned
into a taxonomy before any claim is processed. One guidance document defines
exactly one `request_type`, derived from that document's title by a pure
function of the title, the `doc_id`, and the document's zero-based position in
the file.

The whole data flow is seven steps, and it reads top to bottom inside
[`app/main.py`](../app/main.py) as two adjacent methods of `TriagePipeline`:
`run_batch` holds steps 1 to 3 and the only loop, and `triage_claim` holds
steps 4 to 7 for one claim.

| Step | Purpose | Helper |
| --- | --- | --- |
| 1 | Validate claim input, then guidance input | `validate_inputs` (`app/main.py`) |
| 2 | Embed guidance into a Chroma cosine index | `embed_guidance` (`app/retrieval.py`) |
| 3 | Derive `available_classifications` from titles | `derive_available_classifications` (`app/taxonomy.py`) |
| 4 | Classify and select the matching guidance | `classify_and_select_guidance` (`app/classify.py`) |
| 4.1 | Apply the frozen urgency rules | `assess_safety` (`app/safety.py`) |
| 5 | Write next action and review notes | `write_response_text` (`app/response_writer.py`) |
| 6 | Calculate the single confidence value | `calculate_confidence` (`app/confidence.py`) |
| 7 | Format the seven-key result | `format_triage_result` (`app/output.py`) |

Every tuned constant lives in [`app/thresholds.py`](../app/thresholds.py) with a
comment recording where it came from.

```mermaid
flowchart TD
    startNode([Start]) --> openApp[Open claims triage application]
    openApp --> apiKey[Optionally enter Gemini API key for this session]

    apiKey --> guidanceChoice{Choose guidance source}
    guidanceChoice -->|Assignment sample| defaultGuidance[Use the bundled guidance documents]
    guidanceChoice -->|Custom guidance| guidanceTemplate[Download guidance JSON template]
    guidanceTemplate --> guidanceUpload[Upload guidance JSON]
    guidanceUpload --> prepareCall["POST /api/guidance/prepare, no claims processed"]
    prepareCall --> validateGuidance{Guidance valid?}
    validateGuidance -->|No| guidanceError[Show validation error, nothing embedded]
    guidanceError --> guidanceChoice
    validateGuidance -->|Yes| embedDocuments
    defaultGuidance --> embedDocuments["Step 2: embed 'title. text' with multilingual-e5-small, passage prefix"]

    embedDocuments --> cacheCheck{Content hash already embedded?}
    cacheCheck -->|Yes| reuseIndex[Reuse the cached index, embed nothing]
    cacheCheck -->|No| buildIndex[Build an isolated Chroma cosine index]
    reuseIndex --> deriveTypes
    buildIndex --> deriveTypes["Step 3: derive one request type per document from its title"]

    deriveTypes --> availableTypes["available_classifications = derived types, then unknown last"]
    deriveTypes --> nearDuplicates["Report document pairs at cosine similarity 0.95 or above"]
    availableTypes --> knowledgeReady[Knowledge base ready]
    nearDuplicates --> knowledgeReady

    knowledgeReady --> claimInput{Choose claim input}
    claimInput -->|Single claim| manualClaim[Enter claim ID and message]
    claimInput -->|Multiple claims| csvTemplate[Download claims CSV template]
    csvTemplate --> csvUpload[Upload completed claims CSV]
    manualClaim --> validateClaims{"Step 1: claim input valid?"}
    csvUpload --> validateClaims
    validateClaims -->|No| claimError[Show field or CSV validation error]
    claimError --> claimInput
    validateClaims -->|Yes| processBatch[Process claims in input order]

    processBatch --> nextClaim[Read next claim ID and message]
    nextClaim --> claimEmbedding["Step 4: embed the claim once, query prefix"]
    claimEmbedding --> guidanceSearch["One guidance search for min(3, document count) ranked results"]

    guidanceSearch --> scoreGate{"Top score at least 0.60?"}
    scoreGate -->|No| lowSimilarity[Select unknown: low similarity abstention]
    scoreGate -->|Yes| marginGate{"Single document, or top-to-second margin at least 0.03?"}
    marginGate -->|Yes| selectedType[Select the top document's derived type and guidance]
    marginGate -->|No| ambiguousType[Select the top type and require human review]

    lowSimilarity --> keyAvailable{Gemini credential available?}
    keyAvailable -->|No| keepUnknown[Keep unknown]
    keyAvailable -->|Yes| geminiClass["Ask Gemini Interactions API for one classification string"]
    geminiClass --> membership{"Returned value is in available_classifications?"}
    membership -->|No| keepUnknown
    membership -->|Yes| geminiType[Adopt the type, map its guidance, and mark mandatory human review]

    selectedType --> reviewDecision
    ambiguousType --> reviewDecision
    keepUnknown --> reviewDecision
    geminiType --> reviewDecision
    nextClaim --> safetySignals["Step 4.1: detect English and Thai safety signals in the message"]
    safetySignals --> finalUrgency[Highest message risk determines urgency]
    safetySignals --> reviewDecision[Combine safety and classification review signals]

    selectedType --> selectedGuidance[Use the guidance mapped to the final request type]
    ambiguousType --> selectedGuidance
    geminiType --> selectedGuidance
    keepUnknown --> noGuidance[Use no guidance for unknown]

    selectedGuidance --> writerKey{Gemini credential available?}
    noGuidance --> writerKey
    finalUrgency --> writerKey
    reviewDecision --> writerKey
    writerKey -->|Yes| llmResponse["Step 5: Gemini returns action and notes as a two-string JSON list"]
    writerKey -->|No| templateResponse["Step 5: bilingual deterministic templates"]
    llmResponse --> validateResponse{Valid JSON list containing two non-empty strings?}
    validateResponse -->|No| templateResponse
    validateResponse -->|Yes| confidenceStep
    templateResponse --> confidenceStep["Step 6: confidence from the top vector score"]

    confidenceStep --> claimResult["Step 7: build the fixed seven-key result"]
    claimResult --> moreClaims{More claims?}
    moreClaims -->|Yes| nextClaim
    moreClaims -->|No| resultArray[Collect results in input order as a bare array]
    resultArray --> showResults[Show the original message beside each result]
    showResults --> downloadChoice{Download results?}
    downloadChoice -->|Yes| downloadJson[Download one JSON file containing all results]
    downloadChoice -->|No| cleanup
    downloadJson --> cleanup[Discard the session key; the guidance index stays in memory only]
    cleanup --> endNode([End])
```

## Knowledge-base analysis

### One document defines one request type

A guidance document is handling knowledge, and a `request_type` is a routing
category. In this design the relationship between the two is one to one: each
document contributes exactly one type, so `available_classifications` always has
one entry per document plus the reserved value `unknown` as its last element.

For the bundled Knowledge Base:

```text
Repair guidance                  AUTO-REPAIR-001   repair_guidance
Third-party injury escalation     AUTO-INJURY-002   third_party_injury_escalation
Water damage                      AUTO-WATER-003    water_damage
Rental reimbursement              AUTO-RENTAL-004   rental_reimbursement
Windscreen replacement            AUTO-GLASS-005   windscreen_replacement
                                                    unknown
```

Derivation is a pure function of the title, with the `doc_id` as a fallback when
the title normalises to nothing and the zero-based index as a last resort. There
is no alias table, no synonym list, no user confirmation step, and no inference
model in the path. A Thai title yields a Thai `request_type`, emitted verbatim
with no transliteration; only JSON keys, the `urgency` literals, `unknown`, and
`doc_id` values are guaranteed to be English.

If uploaded guidance contains no rental-related document, `rental_reimbursement`
is not offered as a classification. The derived list is reported by
`POST /api/guidance/prepare`, which processes no claims, so no triage response
body gains a new key.

### A title is part of the embedded passage

Each document is embedded as `"{title}. {text}"` with the E5 `passage:` prefix.
The title is therefore both the input to type derivation and part of the vector
used for classification. Editing it can change the score and ranking.

### Near-duplicate documents require review

Because each document is its own type, two documents that say nearly the same
thing become two nearly identical types. A claim that matches both can produce a
top-to-second margin below 0.03. The classifier keeps the top type, records
`ambiguous_guidance_match`, and requires human review.

`POST /api/guidance/prepare` reports document pairs whose embedding vectors have
cosine similarity of at least 0.95, so ambiguity is visible before triage.
Merging documents that represent the same handling type remains recommended.

### Deferred: one request type covering more than one document

Letting one `request_type` cover a set of documents is deferred future work. It
needs either a mapping step or a title convention that encodes the group, and
both reintroduce the inference logic this design removed. The merge workaround
above is the interim answer.

### The retired intent seed file and Thai coverage

An earlier prototype carried `data/intents.json`: manually written synthetic
English and Thai example sentences per category, averaged into one vector per
category and compared against the claim. That file is deleted, and with it the
Thai seed sentences that used to help a Thai message match an English category.
The current `multilingual-e5-small` embedding model and bundled guidance are
multilingual: every bundled guidance body contains its English policy wording
and a concise Thai equivalent with common claim phrases. Thai performance still
needs labelled evaluation rather than assumption.

The path a Thai claim takes when that alignment is not enough is explicit and
safe by construction:

1. the guidance search misses the 0.60 threshold, so the classifier abstains to
   the reserved `unknown`;
2. Gemini classifies against `available_classifications` when a credential is
   available, and any value outside that list is replaced with `unknown`;
3. either outcome marks the claim for mandatory human review, and the response
   text is still written in Thai because language selection reads the claim
   message only.

Over the bundled Knowledge Base, a Thai claim is expected to emit either its
covering document's type or `unknown`, never a different bundled type. A
production system would replace the retired seeds with claims-specialist
approved Thai, English, and mixed-language guidance and a labelled evaluation
set.

## Classification

Technical method:

> Multilingual sentence-embedding retrieval, top-1 with margin-based review

1. Embed the claim once with `intfloat/multilingual-e5-small` and the `query:`
   prefix.
2. Query the Chroma cosine index, keeping the top
   `min(3, document count)` results for selection and ambiguity review.
3. Read the top result's type straight out of `available_classifications` by the
   document's Knowledge Base position, so classification and retrieval can never
   disagree.
4. Select that top type whenever its score is at least 0.60.
5. When the top-to-second margin is below 0.03, keep the selected top type but
   require human review and record `ambiguous_guidance_match`.
6. When the top score is below 0.60, select `unknown`, then ask Gemini when a
   credential exists.
7. Gemini receives the claim message and the runtime classification list through
   `client.interactions.create(...)` and returns only its proposed classification
   string.
8. Enforce membership in `available_classifications` after the response. A
   non-member value is replaced with `unknown`.
9. Select the guidance document at the final type's taxonomy position. A
   confident vector-search result therefore keeps its top document, while a Gemini
   fallback receives the document belonging to Gemini's validated type.

Classification and guidance selection remain one operation: the type comes from
the top document's taxonomy position, so it cannot drift from that document.

Scores are `clamp(1 - cosine_distance, 0, 1)` rounded to four decimals. They are
not calibrated probabilities. Ties break on Knowledge Base input order.

## Threshold selection

`0.60` is the only abstention gate. The `0.03` margin is an ambiguity-review
threshold: it never changes the selected top type or invokes Gemini. Neither
value is statistically calibrated.

Observed margins from earlier manual runs, for scale:

```text
Input                                      Margin
รถเสีย รถชนทำไงเนี่ย help                 0.0275
Please call me about my claim.             0.0227
Water damage + rental request              0.0109
I need help.                               0.0058
```

These cases now retain the top type when its score passes 0.60, while the thin
margin forces human review. The margin threshold controls review volume rather
than classification coverage.

Thresholds should be selected by:

1. creating labelled English, Thai, and mixed-language cases;
2. including clear, ambiguous, unknown, negated, and multi-intent messages;
3. sweeping score and margin thresholds;
4. measuring per-class precision/recall and unknown rejection quality;
5. weighting false-safe or false-low decisions more heavily;
6. approving the selected thresholds with claims operations.

Adding a document that covers a real gap is safer than lowering the global
threshold to make one example pass.

## Urgency logic

[`app/safety.py`](../app/safety.py) reads only the original claim message. It
detects approved English and Thai risk phrases and returns an urgency,
mandatory-review boolean, and internal risk flags. High-risk injury, legal, or
fraud language emits `high`; emergency, water/mold, coverage, or complaint
language emits `medium`; no detected risk emits `low`.

The dynamically derived `request_type` has no base urgency and cannot alter this
result. Classification abstention and Gemini fallback affect mandatory review,
not urgency. Gemini never proposes urgency.

Risk flags are internal. They map to none of the seven result keys and reach the
caller only as `human_review_notes` text.

Extending urgency into approved, versioned configuration — reviewed phrases,
negation handling, severity levels, human sign-off on
safety-critical settings — is deferred. See
[Production design](Deliverable_Docs.md#8-human-review-workflow) for how
high-risk cases should leave the prototype and enter a review queue.

## Confidence

Classification and retrieval are one search, so the confidence for a
vector-selected type is simply that search's top cosine score:

```text
confidence = round(clamp(top guidance-search score, 0.0, 1.0), 2)
```

with this precedence applied in order:

- `0.60` fixed when Gemini supplied a non-`unknown` `request_type`;
- `0.0` when the final type is `unknown`;
- otherwise the rounded top vector score, regardless of margin.

No urgency term appears anywhere in the calculation, and there is no
`urgency_confidence` value. Confidence is an explainable ranking heuristic, not
a calibrated probability. Margin can require human review without reducing it. See
[Evaluation](Deliverable_Docs.md#how-to-measure-classification-quality) for how
classification quality is measured.

## Response writing

Gemini writes `recommended_next_action` and `human_review_notes` when a
credential is available. The application sends the claim message, selected
classification, resolved urgency, and at most one cited guidance snippet through
`client.interactions.create(...)`.

Gemini is asked to return only a JSON list in this order:

```json
["recommended_next_action", "human_review_notes"]
```

The result is accepted only when it parses as exactly two non-empty strings. An
API error, empty output, invalid JSON, or the wrong list shape discards the
entire model response and falls back to the deterministic bilingual templates,
with no partial merge. The cited `doc_id` is mapped deterministically from the
validated `request_type`; Gemini never writes or invents it.

Thai output is requested when the claim message holds at least three Thai
characters, counted with repeats; guidance language never selects the response
language.

### Prompt-listed classifications are guidance, not enforcement

The members of `available_classifications` are listed in the classification
prompt, but the model still returns plain text. The post-response membership
check is therefore the structural enforcement. A non-member value is replaced
with `unknown`, an internal flag records the substitution, and
`human_review_notes` states that an out-of-taxonomy classification was replaced.

## File contracts

### Claims CSV

```csv
claim_id,message
CLM-1003,"Third-party claimant reports neck pain and threatens legal action."
```

### Guidance JSON

The uploaded file keeps the assignment's original format, with no display-label
field and no type field: the `title` is both the human-readable document name
and the sole title input to type derivation.

```json
[
  {
    "doc_id": "AUTO-INJURY-002",
    "title": "Third-party injury escalation",
    "text": "Any third-party injury allegation, or legal risk should be escalated to a liability adjuster."
  }
]
```

An uploaded Knowledge Base is embedded into its own isolated in-memory Chroma
collection, keyed by a content hash so identical content is reused, and is not
persisted.

### Downloaded result JSON

One result file contains an array. Every result preserves exactly the seven
assignment keys, with no null values and at most one `relevant_guidance` entry.

## Gemini key handling

The key is optional. Without it, confident retrieval-based classifications and
the bilingual response templates keep the application fully runnable. If
supplied, the key is held only for the current session/request, sent to the
backend over HTTPS, excluded from logs, and discarded at the end. It must never
be embedded in frontend source code or committed to the repository.

`POST /api/gemini/check` performs one minimal Interactions API call and reports
whether the configured key and model can return text. It sends no claim or
guidance data.
