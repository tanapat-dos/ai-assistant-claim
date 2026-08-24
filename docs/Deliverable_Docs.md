# AI Tool Usage

## เครื่องมือ AI ที่ใช้

ในการพัฒนา Prototype นี้ ผมใช้ Kiro และ Cursor

## ใช้สำหรับอะไร

หลัก ๆ ใช้ช่วยในเรื่อง:

- พัฒนา Frontend
- ช่วยเลือก Technology Stack
- สร้าง System / Architecture Diagram
- ออกแบบ UI และโครงสร้างระบบ
- ช่วย Generate และ Refactor Code
- ช่วยเปรียบเทียบแนวทาง Technical Design หลาย ๆ แบบ

## ตัวอย่าง Prompt หรือ Task ที่ให้ AI ช่วย

สำหรับส่วน LLM Classification ผมให้ AI ช่วยสร้าง Logic ในลักษณะนี้:  
For Classification, we should have like a LLM classification using Gemini 3-5-flash-lite and the System Intrsucture should include the tasks to let LLM know how to classify the claim messages from our available classification. จากตัวอย่างแบบนี้

```python
from google import genai
client = genai.Client()
interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=(
        "I have this {claim_messages} and this set of available classifications "
        "{available_classification}. Classify the message and return only "
        "the classification result as a string."
    )
)
result = interaction.output_text
```

ส่วนการสร้าง recommended_next_action และ human_review_notes ผมให้ AI ช่วยสร้างผลลัพธ์โดยอ้างอิงจากข้อมูลใน handling_snippets ที่ Retrieve มาเท่านั้น เช่น:  
For the  recommended_next_action and human_review_notes, the logic should be that we derive from the provided snippets so the context is correct, and the result should be in this format.

```python
interaction = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=(
        "I have this {claim_messages} and these {handling_snippets}. "
        "Create a recommended_next_action and human_review_notes derived "
        "from the text in the provided snippets. Return the result as "
        "[recommended_next_action, human_review_notes]."
    )
)
result = interaction.output_text
```



## ตัวอย่าง Output ที่ AI แนะนำ แต่ผมเปลี่ยนหรือเลือกไม่ใช้

ในช่วงแรก AI แนะนำให้ใช้ LLM-based Classification เป็นหลัก แต่ผมปรับ Design ให้มี Embedding / NLP-based Classification เป็นอีกแนวทาง เพื่อช่วยลดจำนวน LLM Calls และควบคุม Cost ได้ดีขึ้น

อีกแนวทางที่ AI แนะนำคือใช้ BAAI bge-reranker-v2-m3 Cross-Encoder สำหรับ Classification โดยนำ Claim Message ไปเทียบกับแต่ละ Classification หรือ Guidance ทีละคู่

ผมมองว่าแนวทางนี้อาจไม่เหมาะกับการ Scale เนื่องจากจำนวน Inference จะเพิ่มตามจำนวน Candidate ซึ่งส่งผลต่อทั้ง Latency และ Compute Cost

ตัวอย่างเช่น:

```text
claim × classification_1
claim × classification_2
claim × classification_3
...
```

ดังนั้นผมจึงเปลี่ยนมาใช้ intfloat/multilingual-e5-small Embedding ร่วมกับ Cosine Similarity

ข้อดีคือ Embedding ของ Classification และ Retrieval Documents สามารถ Precompute ไว้ล่วงหน้าได้ และตอน Runtime จะต้อง Embed เฉพาะข้อความใหม่ของผู้ใช้งาน

นอกจากนี้ยังสามารถใช้ Embedding Model ตัวเดียวกันร่วมกันได้ทั้งในส่วนของ Classification และ Vector Retrieval ทำให้ Architecture เรียบง่ายขึ้นและมีประสิทธิภาพมากกว่า

## ส่วนที่ยังไม่มั่นใจเต็มที่

ส่วนที่ผมยังไม่มั่นใจมากที่สุดคือ Frontend และ UI Design

พื้นฐานหลักของผมอยู่ทางด้าน Backend, Data และ AI Engineering ดังนั้นใน Prototype นี้จึงใช้ AI Coding Assistant ช่วยในส่วน Frontend และการออกแบบ UI ค่อนข้างมาก

# Evaluation Requirements



## What success means for this prototype

ความสำเร็จของ prototype นี้ คือสามารถให้ผู้ใช้งานที่ไม่ใช่สาย Technical ใช้งานได้จริง สามารถพัฒนาต่อจาก feedback และข้อมูลการใช้งานจริงได้อย่างต่อเนื่อง และสร้าง Business Impact ได้ เช่น ลดต้นทุน ลดงาน Manual หรือเพิ่ม Productivity

ในระยะ Prototype ไม่จำเป็นต้องมี Classification Accuracy ที่สมบูรณ์แบบ แต่ควรมีความแม่นยำเพียงพอสำหรับการ Automate เคสที่มีความเสี่ยงต่ำ และสามารถระบุเคสที่ไม่มั่นใจเพื่อส่งต่อให้ Human Review ได้อย่างชัดเจน

## Test cases / Expected outputs

มีสองชั้น:

1. `python -m pytest` — step tests จำนวน 25 เคส ใช้ offline doubles ไม่ต้องมี Gemini key และไม่ต้องดาวน์โหลด embedding model ตรวจสัญญา JSON 7 keys, validation, taxonomy, retrieval cache, urgency phrases, และ fallback ของ Gemini
2. `python eval_cases.py` — labelled scorecard 17 เคส ใน [`eval_cases.py`](../eval_cases.py) แต่ละเคสมี expected output เป็น `request_type`, `urgency`, และ `doc_id` (หรือไม่มี citation เมื่อ gold เป็น `unknown`)

กลุ่มเคสใน eval:

- `english` / `thai` / `mixed` — ข้อความเคลมภาษาอังกฤษ ไทย และไทยปนอังกฤษ
- `short` / `noisy` / `ambiguous` / `multi_intent` — ข้อความไม่สมบูรณ์ สะกดผิด กำกวม และสองความตั้งใจในข้อความเดียว

โหมด default ของ `eval_cases.py` เป็น keyword ranker สำหรับรันเร็ว ไม่ใช่คุณภาพของโมเดลจริง ต้องใช้ `--real` เพื่อวัด `multilingual-e5-small` + Chroma:

```powershell
python -m pytest
python eval_cases.py
python eval_cases.py --real
```

## How to measure classification quality

จะวัดด้วย Metrics หลัก ได้แก่:

- Accuracy เพื่อดูภาพรวมว่าระบบทำนายถูกต้องกี่เปอร์เซ็นต์
- Precision เพื่อดูว่าเมื่อระบบจัดเข้า Class ใดแล้ว มีความถูกต้องมากน้อยแค่ไหน
- Recall เพื่อดูว่าระบบสามารถจับเคสที่ควรอยู่ใน Class นั้นได้ครบมากน้อยแค่ไหน
- F1 Score เพื่อดูสมดุลระหว่าง Precision และ Recall

วัดทั้งภาพรวมและแยกกลุ่มภาษา เพื่อไม่ให้คะแนนภาษาอังกฤษกลบปัญหาภาษาไทยหรือ mixed language

ผลล่าสุดของ `python eval_cases.py --real` (Gemini ปิด, ใช้ E5 + Chroma จริง):

| | Type | Urgency |
| --- | --- | --- |
| Accuracy | 0.71 (12/17) | 1.00 (17/17) |
| macro-F1 | 0.67 | 1.00 |

แยกกลุ่ม (`type_acc`):

| group | n | type_acc | urg_acc |
| --- | --- | --- | --- |
| english | 6 | 0.83 | 1.00 |
| thai | 3 | 1.00 | 1.00 |
| mixed | 2 | 1.00 | 1.00 |
| noisy | 2 | 1.00 | 1.00 |
| short | 2 | 0.00 | 1.00 |
| ambiguous | 1 | 0.00 | 1.00 |
| multi_intent | 1 | 0.00 | 1.00 |

เคสภาษาที่มีสัญญาณเคลมชัด (ซ่อม น้ำ บาดเจ็บ รถเช่า กระจก) ผ่านทั้งไทย อังกฤษ และ mixed ส่วนที่พลาดคือเคสสั้น กำกวม และ multi-intent ไม่ใช่ช่องว่างภาษา

โหมด keyword ออฟไลน์ได้ 17/17 เพราะ ranker ถูกเขียนให้ตรง gold labels ใช้ยืนยันว่าสคริปต์และฉลากรันได้ ไม่ใช่ตัวเลขคุณภาพ retrieval

## How to measure retrieval or answer quality

สำหรับ Retrieval ใน eval ชุดนี้ ดูว่า `relevant_guidance[0].doc_id` ตรงกับ gold `doc_id` หรือไม่ (citation hit) ซึ่งผูกกับ type เพราะ classification กับ guidance มาจาก search เดียวกัน

`reason` ในผลลัพธ์เป็นข้อความเทมเพลตหรือ Gemini ที่ grounded จาก snippet ที่ถูกเลือก ไม่ใช่คำอธิบายค่า cosine ดังนั้น relevance ของเอกสารดูที่ `doc_id` ที่ถูก cite ไม่ได้ดูที่ประโยค reason

สำหรับคุณภาพของคำตอบ โดยเฉพาะ `human_review_notes` และ `recommended_next_action` ควรมี Human-in-the-Loop เข้ามาตรวจสอบว่าผลลัพธ์ถูกต้องและเหมาะสมหรือไม่ แล้วนำ Feedback เหล่านี้กลับมาใช้ปรับปรุงระบบต่อไป

## Key failure modes

ชุด `--real` ที่รันด้านบนพลาด 5 เคส ซึ่งตรงกับ limitation ของ prototype:

ข้อความสั้นหรือกำกวมที่ควรเป็น `unknown` ถูกดึงไป `third_party_injury_escalation` เพราะ top score ยังสูงกว่า threshold 0.60 เช่น:

> “Please call me about my claim.”
> “ขอความช่วยเหลือ”
> “I need help with my claim.”

Application นี้เลือกได้แค่ top-1 type ต่อข้อความ จึงยังไม่รองรับ multiple intents จริง เช่น:

> “น้ำเข้ารถแล้วก็อยากเบิกค่ารถเช่าด้วย”

Gold ของเคสนี้เป็น `water_damage` แต่ E5 เลือก `rental_reimbursement` ถ้าจะรองรับสองความตั้งใจต้อง classify มากกว่าหนึ่งประเภทและดึงมากกว่าหนึ่งเอกสาร ซึ่งอยู่นอก scope นี้

ข้อความ fraud ที่ไม่มี handling signal ถูก assign type ผิดทั้งที่ urgency ถูกเป็น `high`:

> “This looks like a staged accident and possible fraud.”

อีกกลุ่มที่ชุดนี้จับได้แล้วและยังผ่านบน E5:

- ข้อความไทยปนอังกฤษ เช่น “อยาก claim rental reimbursement ค่ารถเช่า 14 วัน”
- สะกดผิด / ภาษาพูด เช่น “which rapair shop can i use, car still drivble, no injry”

## What should require human review

เคสที่มีระดับ High Urgency หรือ High Risk ควรต้องผ่าน Human Review ซึ่งในชุดนี้ urgency ของทั้ง 17 เคสรวม injury, legal, water/coverage, และ fraud ตรง gold ทั้งหมด

นอกจากนี้ เคสสั้น กำกวม และ multi-intent ควรเข้า review ด้วย แม้ confidence จะดูสูง เพราะ live search อาจไม่ abstain

ในช่วง Pilot Phase หากมีการใช้ LLM เช่น Gemini เพื่อสร้าง `human_review_notes` หรือ `recommended_next_action` ควรให้ Human ตรวจสอบผลลัพธ์ก่อนนำไปใช้จริง เพื่อยืนยันคุณภาพ ลดความเสี่ยง และเก็บ Feedback สำหรับปรับปรุงระบบก่อนเข้าสู่ Production เต็มรูปแบบ

# Production Design Note

หากต้องพัฒนา prototype นี้ไปเป็น production solution ผมจะออกแบบ architecture ให้แยกส่วนชัดเจนระหว่าง model, application, retrieval, security และ monitoring เพื่อให้สามารถ scale, monitor และปรับเปลี่ยนแต่ละ component ได้โดยไม่กระทบทั้งระบบ

## 1. Model Endpoint

เนื่องจากประสบการณ์ hands-on หลักของผมอยู่บน GCP ผมจะเลือกใช้ Vertex AI เป็น model endpoint หลัก และ deploy application บน Cloud Run

อย่างไรก็ตาม architecture นี้สามารถ map ไปยัง Azure ได้ค่อนข้างตรง เช่น

- Vertex AI → Azure OpenAI หรือ model endpoint ที่องค์กรอนุมัติ
- Cloud Run → Azure Container Apps
- API Gateway → Azure API Management

ดังนั้นแม้ implementation เดิมจะอยู่บน GCP แต่แนวคิดของ architecture ไม่ได้ผูกกับ cloud provider ใด provider หนึ่ง และสามารถย้ายไปใช้ Azure stack ขององค์กรได้

## 2. Retrieval Layer

สำหรับ retrieval layer ผมจะเลือกใช้ PostgreSQL ร่วมกับ pgvector เพราะสามารถรวมทั้ง

- structured data
- metadata filtering
- vector similarity search

ไว้ใน database เดียวกันได้ ซึ่งช่วยลดความซับซ้อนของ infrastructure และควบคุมต้นทุนได้ง่าย

ส่วนข้อมูลอย่าง conversation history, session state หรือ user interaction history ผมอาจแยกเก็บไว้ใน Firestore

ในอนาคตข้อมูลส่วนนี้ยังสามารถนำไปใช้ทำ semantic cache หรือ cache สำหรับคำถามที่มีความหมายใกล้เคียงกัน เพื่อลดจำนวนครั้งที่ต้องเรียก LLM และช่วย optimize cost เพิ่มเติม

หากเป็น Azure และในอนาคตระบบต้องรองรับ enterprise search ที่ซับซ้อนขึ้น เช่น hybrid search, semantic ranking หรือ indexing เอกสารจำนวนมาก ก็สามารถพิจารณาใช้ Azure AI Search แทนหรือเสริม retrieval layer ได้

## 3. API และ Service Deployment

Application จะถูก deploy บน Cloud Run และเชื่อมต่อกับ API Gateway

API Gateway จะทำหน้าที่เป็น governance layer ระหว่าง application กับ platform หลัก เช่น

- authentication
- authorization
- rate limiting
- request validation
- API usage control
- logging

ถ้าเป็นฝั่ง Azure แนวทางที่ใกล้เคียงกันคือใช้ Azure Container Apps ร่วมกับ Azure API Management

## 4. Monitoring และ Logging

ใน production ผมจะ monitor ทั้งในมุมของระบบและคุณภาพของ AI เช่น

- latency
- request volume
- error rate
- token usage
- model cost
- classification confidence
- retrieval quality
- incident หรือ service failure

ข้อมูลเหล่านี้สามารถ monitor ผ่าน cloud monitoring service และส่ง alert ไปยัง chatroom ของทีม เช่น Google Chat หรือ Microsoft Teams ได้

นอกจาก technical monitoring แล้ว ผมจะเพิ่มช่องทางให้ผู้ใช้งานสามารถ ให้คะแนนหรือ feedback กับผลลัพธ์ เช่น ถูกหรือไม่ถูก หรือคำตอบมีประโยชน์หรือไม่

Feedback เหล่านี้สามารถนำกลับมาใช้เป็น evaluation dataset และใช้ปรับปรุง model, prompt หรือ retrieval logic ต่อไปได้

## 5. Security, Privacy และ Access Control

ในด้าน security ผมจะกำหนดการเข้าถึงเป็นหลายระดับ

ระดับแรกคือ infrastructure และ API layer เช่น

- authentication ที่ API Gateway
- API key หรือ service identity
- role-based access control
- จำกัดสิทธิ์ของแต่ละ service
- จำกัดว่า application ใดสามารถเรียก endpoint ใดได้

ถ้าเป็น application ที่ใช้ภายในองค์กร ผมแนะนำให้เชื่อมกับ corporate identity หรือ company login มากกว่าการใช้ API key กับ end user โดยตรง

นอกจากนี้ต้องมีการจัดการข้อมูลส่วนบุคคลให้สอดคล้องกับ PDPA เช่น

- เก็บเฉพาะข้อมูลที่จำเป็น
- จำกัดสิทธิ์ในการเข้าถึง
- หลีกเลี่ยงการส่ง PII ที่ไม่จำเป็นไปยัง model
- กำหนด retention period
- สามารถตรวจสอบได้ว่าใครเข้าถึงข้อมูลอะไร



## 6. Data Residency และ Vendor Risk

ก่อนนำระบบขึ้น production ต้องตรวจสอบ requirement ขององค์กรว่า

- ข้อมูลต้องอยู่ใน region ใด
- ข้อมูลสามารถส่งออกนอกประเทศได้หรือไม่
- model provider มีนโยบายเก็บข้อมูลหรือใช้ข้อมูลเพื่อ training หรือไม่
- มี requirement ด้าน compliance หรือ data residency หรือไม่

หากข้อมูลมีความ sensitive สูง อาจต้องเลือก region, model endpoint และ storage ให้สอดคล้องกับ policy ขององค์กร

ในเชิง vendor risk ผมจะพยายามออกแบบ application ไม่ให้ผูกกับ model provider มากเกินไป เช่นสร้าง abstraction layer [open router] สำหรับเรียก model เพื่อให้สามารถเปลี่ยนจาก Vertex AI ไป Azure OpenAI หรือ model provider อื่นได้ง่ายขึ้น

## 7. Cost Control

ในระดับ infrastructure สามารถควบคุม cost ได้ด้วยการกำหนด resource และ scaling policy เช่น

- CPU / Memory ของ Cloud Run
- minimum และ maximum instance
- concurrency
- timeout
- request rate limit
- queue หรือ backpressure mechanism

ในระดับ AI ก็สามารถควบคุม cost เพิ่มเติมได้ เช่น

- จำกัด token
- เลือกใช้ model ขนาดเล็กสำหรับ task ง่าย ๆ
- ใช้ classification หรือ rule-based logic ก่อนเรียก LLM
- ใช้ semantic cache
- จำกัดจำนวน retrieval documents
- track cost ต่อ user หรือ per feature

ดังนั้น cost control ไม่ควรทำเฉพาะ infrastructure แต่ควรดูตั้งแต่ application logic ไปจนถึง model usage

## 8. Human Review Workflow

สำหรับเคสที่มีความเสี่ยงสูง เช่น

- claim ที่มี impact สูง
- coverage ที่ไม่ชัดเจน
- อุบัติเหตุหรือการบาดเจ็บ
- fraud indicator
- complaint
- legal escalation

ระบบไม่ควรให้ AI ตัดสินใจเองทั้งหมด

ถ้าระบบตรวจพบว่าเคสต้องใช้ human review ผมจะออกแบบ workflow ให้ส่งเคสเข้า ระบบแชทหรือ work queue ของพนักงานโดยตรง

จากนั้นจะมี dashboard สำหรับหัวหน้างานหรือ operation team เพื่อดูว่า

- มีเคสใดรอ review อยู่
- ใครเป็นผู้รับผิดชอบ
- เคสไหนใกล้เกิน SLA
- เคสไหนถูก escalate
- ผลการตัดสินสุดท้ายคืออะไร

ข้อดีคือช่วยลดโอกาสที่เคสสำคัญจะตกหล่น และผลจาก human review ยังสามารถนำกลับมาใช้เป็น labelled data เพื่อพัฒนาระบบต่อได้

## 9. Model, Prompt และ Version Lifecycle

สำหรับ application deployment ผมจะใช้ version control ผ่าน source control และ deployment revision ของ Cloud Run

แต่ใน production ผมจะ version แยกอย่างน้อย 3 ส่วน

- application version
- model version
- prompt version

ทุก request ควรสามารถ trace กลับได้ว่าใช้ model ไหน prompt version ไหน และ application version ไหน

ก่อนเปลี่ยน model หรือ prompt ควรมี evaluation dataset และทดสอบ version ใหม่เทียบกับ version ปัจจุบันก่อน deploy

ถ้า performance แย่ลงควรสามารถ rollback กลับ version ก่อนหน้าได้อย่างรวดเร็ว

## 10. Thai และ English Evaluation

เนื่องจากผู้ใช้งานจริงอาจใช้ทั้งภาษาไทย ภาษาอังกฤษ และภาษาไทยปนอังกฤษ ผมจะไม่ประเมินด้วย dataset ภาษาเดียว

Evaluation dataset ควรแบ่งอย่างน้อยเป็น

- ภาษาไทย
- ภาษาอังกฤษ
- Thai-English mixed
- ข้อความสั้นหรือไม่สมบูรณ์
- spelling error หรือภาษาพูด
- ambiguous messages
- multiple intents

จากนั้นวัด performance แยกแต่ละกลุ่ม เพื่อให้เห็นว่าระบบอาจทำงานได้ดีในภาษาอังกฤษ แต่ performance ตกในภาษาไทยหรือ mixed language หรือไม่

สำหรับ classification ผมจะดู Accuracy, Precision, Recall และ F1 score ต่อ class

ส่วน retrieval และ generated answer จะประเมินแยกกัน เช่น retrieval relevance, answer correctness, groundedness และ human feedback

สุดท้ายผมจะใช้ production feedback มาสร้าง continuous improvement loop:

> User interaction → Feedback / Human Review → Evaluation Dataset → ปรับ Model / Prompt / Retrieval → Re-evaluate → Deploy

แบบนี้จะทำให้ระบบไม่ได้หยุดแค่ prototype แต่สามารถพัฒนาไปตามข้อมูลและปัญหาที่เกิดขึ้นจริงใน production ได้ครับ
## 11. Local Context และ Communication / Trade-offs

ระบบถูกออกแบบโดยคำนึงถึงบริบทการใช้งานจริงในประเทศไทย ทั้งข้อความภาษาไทย ภาษาอังกฤษ และข้อความแบบ Thai-English mixed รวมถึงการจัดการข้อมูลส่วนบุคคลให้สอดคล้องกับ PDPA

ในด้าน Classification ผมเลือกใช้แนวทางแบบ **Tiered Classification** เพื่อให้ Balance ระหว่าง Quality, Cost, Latency และ Scalability โดยใช้ **Embedding / Vector Similarity** เป็น Primary Classification สำหรับเคสทั่วไป เพราะทำงานได้เร็วและมีต้นทุนต่ำกว่า และใช้ **LLM เป็น fallback** สำหรับเคสที่กำกวม, confidence ต่ำ หรือมีความซับซ้อนมากขึ้น

Trade-off ของการใช้ LLM คือมี Cost และ Latency สูงกว่า รวมถึงยังมีความเสี่ยงจาก Hallucination ดังนั้นเคส High Risk หรือผลลัพธ์สำคัญจาก LLM เช่น `recommended_next_action` และ `human_review_notes` ควรผ่าน **Human-in-the-Loop** โดยเฉพาะในช่วง Pilot Phase

Feedback จาก Human Review สามารถนำกลับมาใช้ปรับปรุง Classification, Prompt, Retrieval และ Threshold ของระบบในรอบถัดไป เพื่อให้ระบบดีขึ้นจากข้อมูลการใช้งานจริงอย่างต่อเนื่อง

แนวทางนี้ช่วยให้สามารถอธิบายข้อจำกัดและ Trade-off ของแต่ละวิธีได้อย่างชัดเจน และเลือกใช้ AI เฉพาะในจุดที่สร้างคุณค่าโดยไม่เพิ่ม Cost หรือความเสี่ยงเกินความจำเป็น
