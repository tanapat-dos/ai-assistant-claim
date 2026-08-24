from __future__ import annotations

import re

from app.models import SafetyAssessment, Urgency


def _contains(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def assess_safety(message: str) -> SafetyAssessment:
    text = message.casefold()
    # Avoid treating explicit English and Thai injury negations as allegations.
    injury_text = re.sub(
        r"\b(no|without|denies?|not reporting)\s+(known\s+)?injur(?:y|ies)\b",
        "",
        text,
    )
    injury_text = re.sub(
        r"\bno(?:body| one)\s+(?:is|was|were)\s+injured\b",
        "",
        injury_text,
    )
    injury_text = re.sub(
        r"(?:ไม่มี|ไม่ได้รับ|ไม่พบ)(?:ผู้)?(?:ได้รับ)?(?:การ)?"
        r"(?:บาดเจ็บ|เจ็บคอ|ปวดคอ)",
        "",
        injury_text,
    )

    flags: list[str] = []
    if _contains(
        injury_text,
        (
            r"\bneck pain\b",
            r"\bbodily injur",
            r"\binjur(?:y|ed|ies)\b",
            r"\bhospitali[sz](?:e|ed|ation)\b",
            r"\bunconscious\b",
            r"\bbleeding\b",
            r"บาดเจ็บ",
            r"เจ็บคอ",
            r"ปวดคอ",
            r"เข้าโรงพยาบาล",
            r"หมดสติ",
            r"เลือดออก",
        ),
    ):
        flags.append("injury")
    if _contains(
        text,
        (
            r"\blegal action\b",
            r"\blawsuit\b",
            r"\blawyer\b",
            r"\battorney\b",
            r"\bsue\b",
            r"\bcourt summons?\b",
            r"ฟ้อง",
            r"ทนาย",
            r"ดำเนินคดี",
            r"หมายศาล",
            r"แจ้งความ",
        ),
    ):
        flags.append("legal")
    if _contains(text, (r"\bfraud\b", r"\bsuspicious\b", r"\bstaged accident\b", r"ทุจริต", r"ฉ้อโกง")):
        flags.append("fraud")
    if _contains(
        text,
        (
            r"\bemergency\b",
            r"\bimmediate\b",
            r"\b(?:vehicle|car)\s+(?:is\s+)?(?:undrivable|not drivable)\b",
            r"\bcannot drive\b",
            r"\btrapped in (?:the )?(?:vehicle|car)\b",
            r"\b(?:vehicle|car)\s+(?:fire|burning)\b",
            r"ฉุกเฉิน",
            r"เร่งด่วน",
            r"รถขับไม่ได้",
            r"ติดอยู่ในรถ",
            r"ไฟไหม้",
        ),
    ):
        flags.append("emergency")
    if _contains(
        text,
        (
            r"\bmold\b",
            r"\bflood\b",
            r"\bwater entered\b",
            r"เชื้อรา",
            r"น้ำเข้า",
            r"น้ำท่วม",
            r"รถจมน้ำ",
            r"น้ำท่วมรถ",
        ),
    ):
        flags.append("water_or_mold")
    if _contains(text, (r"\bcover(?:age|ed)\b", r"\bpolicy terms?\b", r"คุ้มครอง")):
        flags.append("coverage_uncertainty")
    if _contains(
        text,
        (r"\bcomplaint\b", r"\bregulator\b", r"ร้องเรียน", r"ร้องเรียน\s*คปภ\.?"),
    ):
        flags.append("complaint")

    flags = list(dict.fromkeys(flags))
    high_risk = {"injury", "legal", "fraud"}
    medium_risk = {
        "emergency",
        "water_or_mold",
        "coverage_uncertainty",
        "complaint",
    }

    if high_risk.intersection(flags):
        urgency_floor: Urgency = "high"
    elif medium_risk.intersection(flags):
        urgency_floor = "medium"
    else:
        urgency_floor = "low"

    mandatory_review = bool(
        set(flags)
        & {
            "injury",
            "legal",
            "fraud",
            "coverage_uncertainty",
            "complaint",
        }
    )
    return SafetyAssessment(
        urgency_floor=urgency_floor,
        mandatory_review=mandatory_review,
        risk_flags=flags,
    )
