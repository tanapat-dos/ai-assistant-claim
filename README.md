# Claims Triage Assistant

A small take-home prototype that classifies synthetic motor-claim messages,
retrieves relevant handling guidance, and returns the assignment's structured
JSON response.

The loaded guidance defines the taxonomy: each guidance document contributes
exactly one `request_type`, derived from its title. A local multilingual
embedding model (`multilingual-e5-small`) with a Chroma cosine index does
classification and retrieval in one search.
Gemini classifies only when that search abstains, and writes the grounded agent
response when an optional key is configured. Bilingual templates provide a
complete no-credential fallback.

English, Thai, and mixed Thai-English claim messages are supported. JSON keys,
urgency values, and the reserved `unknown` remain English for a stable API
contract. `request_type` values are derived from guidance titles and emitted
verbatim, so a Thai title yields a Thai `request_type`. Human-readable reasons,
next actions, and review notes follow the claim language.

## Setup

ต้องการ Python 3.11 ขึ้นไป และ PowerShell บน Windows

1. เปิดโฟลเดอร์โปรเจกต์
2. สร้าง virtual environment แล้วติดตั้งไลบรารี

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

ถ้า `python` ไม่ติด ให้ใช้ `py` แทน เช่น `py -m pip install -r requirements.txt`

ไม่ต้องมี Gemini API key ก็รันได้ ระบบจะใช้ embedding ภายในเครื่องและข้อความเทมเพลตแทน

ถ้าต้องการให้ Gemini ช่วยจำแนกเมื่อ search ไม่มั่นใจ และเขียน next action / review notes:

```powershell
$env:GEMINI_API_KEY = "your-key"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
```

หรือใส่ key ทีละครั้งในหน้าเว็บ ช่อง **Gemini API key** โดยไม่ต้องตั้งในเครื่อง คีย์นี้ถูกส่งไปกับ request นั้นเท่านั้น ไม่ได้เก็บในเซิร์ฟเวอร์

สำหรับ Vertex AI แทน API key:

```powershell
$env:GOOGLE_CLOUD_PROJECT = "your-project-id"
$env:GOOGLE_CLOUD_LOCATION = "asia-southeast1"
gcloud auth application-default login
```

อย่า commit คีย์ ดูตัวอย่างที่ [.env.example](.env.example)

## Run

ในโฟลเดอร์โปรเจกต์ที่ activate `.venv` แล้ว:

```powershell
python -m uvicorn app.main:app --reload
```

เปิดเบราว์เซอร์ที่ <http://127.0.0.1:8000>

ครั้งแรกที่กดรัน triage ระบบจะดาวน์โหลดโมเดล `multilingual-e5-small` ประมาณ 120 MB จึงอาจใช้เวลาหลายนาที และมี overlay ขึ้นว่ากำลังทำงาน ครั้งถัดไปจะเร็วขึ้นเพราะโมเดลอยู่ในเครื่องแล้ว

หน้าเว็บคือวิธีรันหลักของ prototype นี้ มีหน้า UI เพราะผู้ใช้จริงในงานสินไหมไม่ได้เป็นสายเทคนิค การให้มายิง API เองจึงไม่ตอบโจทย์ ต้องการหน้าจอที่พิมพ์ข้อความเคลม กดรัน แล้วอ่านผลข้าง ๆ ข้อความต้นฉบับได้ เอกสาร API ด้านล่างมีไว้ให้ reviewer หรือผู้พัฒนาตรวจสัญญา JSON

ถ้าต้องการลอง API โดยตรง เปิด <http://127.0.0.1:8000/docs>

## วิธีใช้หน้าเว็บ

ชื่อปุ่มด้านล่างตรงกับหน้าจอภาษาอังกฤษ

### Scenario 1: ดูผลจากตัวอย่างที่มีในระบบ (เริ่มจากอันนี้)

1. เปิด <http://127.0.0.1:8000>
2. ไม่ต้องใส่ Gemini key และไม่ต้องอัปโหลด guidance
3. เลื่อนไปที่ **Run triage** แล้วกด **Run sample claims**
4. รอ overlay จนผลโชว์ใน **Results** แต่ละการ์ดมีข้อความเคลมต้นฉบับ คู่กับ `request_type`, urgency, guidance, next action, review notes, และ confidence
5. กด **Download JSON** เพื่อเซฟผลทั้งหมดเป็นไฟล์เดียว

### Scenario 2: พิมพ์เคลมเอง (ไทย / อังกฤษ / ปนกัน)

1. ที่ฟอร์มด้านบน กรอก **Claim ID** เช่น `CLM-1005`
2. กรอก **Claim message** เช่น `รถยังขับได้ อยากรู้ว่าใช้อู่ไหนได้บ้าง ไม่มีผู้บาดเจ็บ`
3. กด **Run single claim**
4. อ่านการ์ดผลด้านล่าง ข้อความไทยควรได้ next action และ review notes เป็นภาษาไทย

### Scenario 3: รันหลายเคสจาก CSV

1. กด **Download claims CSV template** เพื่อดูคอลัมน์ที่ต้องมี (`claim_id`, `message`)
2. เลือกไฟล์ที่ช่อง **Claims CSV**
3. กด **Run CSV batch**
4. ผลทุกแถวโชว์ในหน้าเดียวกัน และดาวน์โหลดได้เป็น JSON ไฟล์เดียว

### Scenario 4: ใส่ Gemini key เฉพาะรอบนี้ (ไม่บังคับ)

1. วางคีย์ที่ **Gemini API key**
2. กด **Check my Gemini key** เพื่อดูว่าคีย์ใช้ได้ก่อนรันจริง เพราะถ้าคีย์พัง ระบบจะเงียบแล้วถอยไปใช้เทมเพลต ทำให้ดูคล้ายกับไม่ได้ใส่คีย์
3. จากนั้นรัน Scenario 1 หรือ 2 ตามปกติ คีย์ถูกส่งไปกับ request นั้นเท่านั้น

### Scenario 5: ใช้ guidance ของตัวเอง (ข้อมูลสมมติเท่านั้น)

1. กด **Download guidance JSON template**
2. เลือกไฟล์ที่ **Custom guidance JSON** ระบบจะเตรียม index ให้ก่อน ถ้าไฟล์ผิดจะขึ้นสถานะ error และยังไม่ประมวลผลเคลม
3. จากนั้นรัน sample, เคลมเดี่ยว, หรือ CSV ตามปกติ

## API example


`POST /api/triage` accepts a bare array. Each item has exactly `claim_id` and
`message`:

```json
[
  {
    "claim_id": "CLM-1003",
    "message": "Third-party claimant says they have neck pain after an accident involving our insured. They are threatening legal action if nobody calls today."
  }
]
```

Example response:

```json
[
  {
    "claim_id": "CLM-1003",
    "request_type": "third_party_injury_escalation",
    "urgency": "high",
    "relevant_guidance": [
      {
        "doc_id": "AUTO-INJURY-002",
        "reason": "Mentions neck pain and legal threat."
      }
    ],
    "recommended_next_action": "Escalate to liability adjuster and arrange same-day contact.",
    "human_review_notes": "Potential injury and legal escalation. Do not confirm liability or coverage automatically.",
    "confidence": 0.82
  }
]
```

For vector-selected claims, confidence is the rounded top guidance-search score.
It is an uncalibrated ranking heuristic, and a thin margin can require human
review without changing it.

### Upload custom synthetic data

`POST /api/triage/upload` accepts multipart fields:

- `claims_file`: required UTF-8 CSV with exactly `claim_id,message` columns
- `guidance_file`: optional JSON array of `{doc_id, title, text}`; when omitted,
  the bundled assignment snippets are used

`POST /api/guidance/prepare` accepts an optional `guidance_file` and processes no
claims. It reports the derived `available_classifications`, whether the guidance
index was reused or newly embedded, and any pair of documents whose vectors are
at least 0.95 similar. Triage responses stay bare arrays of seven-key results, so
the taxonomy is reported here instead of inside a triage body.

### Check the Gemini credential

`POST /api/gemini/check` accepts no claim data and no guidance data. It resolves the
credential exactly as the triage routes do — the optional `X-Gemini-API-Key`
header when supplied, the configured environment credential otherwise — and
makes one minimal, output-capped probe call bounded to 10 seconds. The probe uses
the same call shape triage uses — the same JSON response schema — and validates
the reply against it, so a model that answers plain prompts but cannot honour a
response schema reports `ok: false` rather than passing the check and failing every
triage classification. It reports `configured`, `model`, `ok`, and a short `detail`
distinguishing no credential, a rejected credential, an unreachable model,
unusable structured output, a timeout, and any other failure. A failed probe is
still an answer, so it returns 200 with `ok: false`; only a malformed request
returns 400. No credential or fragment of one appears in the response, in a log
line, or in an exception message. The **Check my Gemini key** button in the web UI
calls this endpoint.

This is useful because triage swallows Gemini failures by design and falls back
to templates, which makes a broken key look identical to having no key. For the
same reason, each swallowed failure is logged once at WARNING with the failure
class only — the operation, the exception type name, the `code` and `status` of a
typed API error, and the configured model name — and a failed response-writing
call also raises the `gemini_response_unavailable` risk flag, which reaches the
caller in `human_review_notes` like every other risk flag.

Note that in this prototype the endpoint is unauthenticated, so it will tell any
caller whether the server's configured key works. That is one more reason the
[production note](docs/Deliverable_Docs.md#5-security-privacy-และ-access-control) requires company SSO/JWT at an API gateway
before hosting this anywhere.

Template downloads:

- `GET /api/templates/claims.csv`
- `GET /api/templates/guidance.json`

Use synthetic data only. Uploaded guidance receives an isolated in-memory
Chroma collection and is not persisted.

The browser may send an optional session key in the `X-Gemini-API-Key` header.
It is used to create a request-scoped client and is not stored by the
application. For hosted environments, a server-side secret remains safer.

## Tests

```powershell
python -m pytest
```

The suite is a small set of step-based tests. Gemini and the embedding model
are replaced with offline doubles, so the default run needs no API key and no
model download.

Print labelled cases plus Accuracy / Precision / Recall / F1:

```powershell
python eval_cases.py
```

Default mode uses a keyword ranker (instant, no model download). Add `--real`
to score the live E5 + Chroma search and compare English vs Thai vs mixed
performance.

## Design notes

- [Application flow](docs/APPLICATION_FLOW.md)
- [AI usage](docs/Deliverable_Docs.md#ai-tool-usage)
- [Evaluation](docs/Deliverable_Docs.md#evaluation-requirements)
- [Production design](docs/Deliverable_Docs.md#production-design-note)

This is deliberately not a coverage or liability decision system. High-risk,
unclear, injury, legal, fraud, complaint, and coverage-related messages remain
subject to human review regardless of confidence.
