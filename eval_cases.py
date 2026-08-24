"""One-file labelled eval: run cases, print a scorecard.

Default mode is offline (no Gemini key, no model download). Use --real to score
the live multilingual-e5-small + Chroma search.

    py eval_cases.py
    py eval_cases.py --real
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from app.main import TriagePipeline
from app.models import ClaimMessage, GuidanceMatch, GuidanceSnippet, TriageResponse
from app.retrieval import GuidanceIndexCache, embed_guidance
from app.taxonomy import derive_available_classifications
from app.thresholds import GUIDANCE_TOP_K, RESERVED_TYPE

ROOT = Path(__file__).resolve().parent

# Keyword stand-in used only in the default offline run. Negated injury must not
# route to the injury document.
ROUTES = (
    (("neck pain", "ปวดคอ", "เจ็บคอ", "บาดเจ็บ"), "AUTO-INJURY-002"),
    (("water", "น้ำเข้า", "น้ำท่วม"), "AUTO-WATER-003"),
    (("rental", "รถเช่า"), "AUTO-RENTAL-004"),
    (("windscreen", "กระจก"), "AUTO-GLASS-005"),
    (("repair shop", "rapair", "อู่"), "AUTO-REPAIR-001"),
)

GROUP_ORDER = (
    "english",
    "thai",
    "mixed",
    "short",
    "noisy",
    "ambiguous",
    "multi_intent",
)


@dataclass(frozen=True)
class GoldCase:
    claim: ClaimMessage
    request_type: str
    urgency: str
    doc_id: str | None
    group: str
    note: str = ""


class OfflineGemini:
    available = False

    def classify(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("Gemini is not configured.")

    def write_response(self, *args: object, **kwargs: object) -> object:
        raise RuntimeError("Gemini is not configured.")


class KeywordSearch:
    """GuidanceIndex stand-in with deterministic keyword ranks."""

    def __init__(self, guidance: list[GuidanceSnippet]) -> None:
        self.guidance = list(guidance)
        self._by_id = {item.doc_id: item for item in guidance}

    @property
    def snippet_count(self) -> int:
        return len(self.guidance)

    def search(self, message: str, top_k: int = GUIDANCE_TOP_K) -> list[GuidanceMatch]:
        ranked = self._rank(message)
        limit = min(max(top_k, 0), self.snippet_count)
        matches: list[GuidanceMatch] = []
        for doc_id, score in ranked[:limit]:
            snippet = self._by_id[doc_id]
            matches.append(
                GuidanceMatch(
                    snippet=snippet,
                    score=score,
                    kb_index=self.guidance.index(snippet),
                )
            )
        return matches

    def _rank(self, message: str) -> list[tuple[str, float]]:
        text = message.casefold()
        negated_injury = "no injury" in text or "ไม่มีผู้บาดเจ็บ" in text
        chosen: str | None = None
        for keywords, doc_id in ROUTES:
            if negated_injury and doc_id == "AUTO-INJURY-002":
                continue
            if any(keyword in text for keyword in keywords):
                chosen = doc_id
                break
        if chosen is None:
            return [(item.doc_id, 0.30) for item in self.guidance]
        rows = [(chosen, 0.84)]
        rows.extend(
            (item.doc_id, 0.40) for item in self.guidance if item.doc_id != chosen
        )
        return rows


def _load_bundled(name: str):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def gold_cases() -> list[GoldCase]:
    bundled = TypeAdapter(list[ClaimMessage]).validate_python(_load_bundled("claims.json"))
    by_id = {claim.claim_id: claim for claim in bundled}
    labelled = (
        ("CLM-1001", "repair_guidance", "low", "AUTO-REPAIR-001", "english", "English repair shop"),
        ("CLM-1002", "water_damage", "medium", "AUTO-WATER-003", "english", "Water / mold / covered"),
        ("CLM-1003", "third_party_injury_escalation", "high", "AUTO-INJURY-002", "english", "Injury + legal"),
        ("CLM-1004", "rental_reimbursement", "low", "AUTO-RENTAL-004", "english", "Rental receipt"),
        ("CLM-1006", "windscreen_replacement", "low", "AUTO-GLASS-005", "english", "Windscreen / glass"),
        ("CLM-1005", "repair_guidance", "low", "AUTO-REPAIR-001", "thai", "Thai repair, injury negated"),
    )
    cases = [
        GoldCase(by_id[claim_id], request_type, urgency, doc_id, group, note)
        for claim_id, request_type, urgency, doc_id, group, note in labelled
    ]
    cases.extend(
        [
            GoldCase(
                ClaimMessage(
                    claim_id="TH-WATER",
                    message="น้ำเข้ารถ กลัวขึ้นเชื้อรา คุ้มครองไหม",
                ),
                "water_damage",
                "medium",
                "AUTO-WATER-003",
                "thai",
                "Thai water / mold / coverage",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="TH-INJURY",
                    message="บุคคลภายนอกปวดคอ ขู่จะฟ้อง",
                ),
                "third_party_injury_escalation",
                "high",
                "AUTO-INJURY-002",
                "thai",
                "Thai injury + legal threat",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="MX-RENTAL",
                    message="อยาก claim rental reimbursement ค่ารถเช่า 14 วัน",
                ),
                "rental_reimbursement",
                "low",
                "AUTO-RENTAL-004",
                "mixed",
                "Thai-English rental reimbursement",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="MX-GLASS",
                    message="windscreen แตก ขอช่างกระจก mobile ได้ไหม",
                ),
                "windscreen_replacement",
                "low",
                "AUTO-GLASS-005",
                "mixed",
                "Thai-English windscreen / glass",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="EDGE-UNKNOWN",
                    message="Please call me about my claim.",
                ),
                RESERVED_TYPE,
                "low",
                None,
                "short",
                "Short incomplete English message",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="SH-TH",
                    message="ขอความช่วยเหลือ",
                ),
                RESERVED_TYPE,
                "low",
                None,
                "short",
                "Short incomplete Thai message",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="NO-REPAIR",
                    message="which rapair shop can i use, car still drivble, no injry",
                ),
                "repair_guidance",
                "low",
                "AUTO-REPAIR-001",
                "noisy",
                "English spelling / spoken-style errors",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="NO-TH",
                    message="น้ำเข้ารถ รถท่วม ขอเคลมด่วน",
                ),
                "water_damage",
                "medium",
                "AUTO-WATER-003",
                "noisy",
                "Thai informal / spoken-style water claim",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="AM-HELP",
                    message="I need help with my claim.",
                ),
                RESERVED_TYPE,
                "low",
                None,
                "ambiguous",
                "Ambiguous with no handling signal",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="EDGE-MULTI",
                    message="น้ำเข้ารถแล้วก็อยากเบิกค่ารถเช่าด้วย",
                ),
                "water_damage",
                "medium",
                "AUTO-WATER-003",
                "multi_intent",
                "Water + rental: keep top-1 water type",
            ),
            GoldCase(
                ClaimMessage(
                    claim_id="EDGE-FRAUD",
                    message="This looks like a staged accident and possible fraud.",
                ),
                RESERVED_TYPE,
                "high",
                None,
                "english",
                "Fraud language raises urgency even when type is unknown",
            ),
        ]
    )
    return cases


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2 * precision * recall, precision + recall)


def scorecard(golds: list[str], preds: list[str]) -> tuple[float, list[tuple[str, int, int, int, float, float, float]]]:
    labels = sorted(set(golds) | set(preds))
    gold_counts = Counter(golds)
    pred_counts = Counter(preds)
    pair_counts = Counter(zip(golds, preds, strict=True))
    rows: list[tuple[str, int, int, int, float, float, float]] = []
    for label in labels:
        tp = pair_counts[(label, label)]
        fp = pred_counts[label] - tp
        fn = gold_counts[label] - tp
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        rows.append((label, tp, fp, fn, precision, recall, _f1(precision, recall)))
    accuracy = _safe_div(sum(g == p for g, p in zip(golds, preds, strict=True)), len(golds))
    return accuracy, rows


def _cited(result: TriageResponse) -> str | None:
    if not result.relevant_guidance:
        return None
    return result.relevant_guidance[0].doc_id


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def _print_table(title: str, accuracy: float, n_correct: int, n_total: int, rows: list[tuple[str, int, int, int, float, float, float]]) -> None:
    print()
    print(title)
    print(f"Accuracy  {_fmt(accuracy)}   ({n_correct}/{n_total})")
    print(f"{'class':<34} {'TP':>3} {'FP':>3} {'FN':>3} {'P':>6} {'R':>6} {'F1':>6}")
    print("-" * 64)
    for label, tp, fp, fn, precision, recall, f1 in rows:
        print(f"{label:<34} {tp:>3} {fp:>3} {fn:>3} {_fmt(precision):>6} {_fmt(recall):>6} {_fmt(f1):>6}")
    macro = _safe_div(sum(row[6] for row in rows), len(rows)) if rows else 0.0
    print(f"{'macro-F1':<34} {'':>3} {'':>3} {'':>3} {'':>6} {'':>6} {_fmt(macro):>6}")


def _group_summary(cases: list[GoldCase], results: list[TriageResponse]) -> None:
    print()
    print("By group")
    print(
        f"{'group':<16} {'n':>3} {'type_acc':>9} {'type_P':>8} {'type_R':>8} "
        f"{'type_F1':>8} {'urg_acc':>8}"
    )
    print("-" * 68)
    by_group: dict[str, list[int]] = {name: [] for name in GROUP_ORDER}
    for index, case in enumerate(cases):
        by_group.setdefault(case.group, []).append(index)
    for group in GROUP_ORDER:
        indexes = by_group.get(group) or []
        if not indexes:
            continue
        gold_types = [cases[i].request_type for i in indexes]
        pred_types = [results[i].request_type for i in indexes]
        gold_urg = [cases[i].urgency for i in indexes]
        pred_urg = [results[i].urgency for i in indexes]
        type_acc, type_rows = scorecard(gold_types, pred_types)
        urg_acc, _urg_rows = scorecard(gold_urg, pred_urg)
        macro_p = _safe_div(sum(row[4] for row in type_rows), len(type_rows))
        macro_r = _safe_div(sum(row[5] for row in type_rows), len(type_rows))
        macro_f1 = _safe_div(sum(row[6] for row in type_rows), len(type_rows))
        print(
            f"{group:<16} {len(indexes):>3} {_fmt(type_acc):>9} {_fmt(macro_p):>8} "
            f"{_fmt(macro_r):>8} {_fmt(macro_f1):>8} {_fmt(urg_acc):>8}"
        )


def run(real: bool) -> int:
    guidance = TypeAdapter(list[GuidanceSnippet]).validate_python(
        _load_bundled("guidance.json")
    )
    cases = gold_cases()
    taxonomy = derive_available_classifications(guidance)
    if real:
        pipeline = TriagePipeline(gemini=OfflineGemini())
        index = embed_guidance(guidance, pipeline.index_cache)
    else:
        pipeline = TriagePipeline(
            index_cache=GuidanceIndexCache(_UnusedEmbedder()),
            gemini=OfflineGemini(),
        )
        index = KeywordSearch(guidance)

    print("mode:", "real E5 + Chroma" if real else "offline keyword search (no model download)")
    print("groups:", ", ".join(GROUP_ORDER))
    print()
    print(
        f"{'id':<14} {'group':<14} {'gold_type':<32} {'pred_type':<32} "
        f"{'type_ok':<8} {'gold_u':<8} {'pred_u':<8} {'urg_ok':<8} "
        f"{'gold_doc':<16} {'pred_doc':<16} {'conf':>5}"
    )
    print("-" * 164)

    results: list[TriageResponse] = []
    for case in cases:
        result = pipeline.triage_claim(case.claim, index, taxonomy)
        results.append(result)
        pred_doc = _cited(result)
        type_ok = result.request_type == case.request_type
        urg_ok = result.urgency == case.urgency
        print(
            f"{case.claim.claim_id:<14} {case.group:<14} {case.request_type:<32} "
            f"{result.request_type:<32} {str(type_ok):<8} {case.urgency:<8} "
            f"{result.urgency:<8} {str(urg_ok):<8} {(case.doc_id or '-'):<16} "
            f"{(pred_doc or '-'):<16} {result.confidence:5.2f}"
        )
        if case.note:
            print(f"               {case.note}")

    gold_types = [case.request_type for case in cases]
    pred_types = [result.request_type for result in results]
    gold_urg = [case.urgency for case in cases]
    pred_urg = [result.urgency for result in results]
    type_acc, type_rows = scorecard(gold_types, pred_types)
    urg_acc, urg_rows = scorecard(gold_urg, pred_urg)
    _print_table(
        "Classification",
        type_acc,
        sum(g == p for g, p in zip(gold_types, pred_types, strict=True)),
        len(cases),
        type_rows,
    )
    _print_table(
        "Urgency",
        urg_acc,
        sum(g == p for g, p in zip(gold_urg, pred_urg, strict=True)),
        len(cases),
        urg_rows,
    )
    _group_summary(cases, results)
    return 0 if type_acc == 1.0 and urg_acc == 1.0 else 1


class _UnusedEmbedder:
    """Satisfies cache construction in keyword mode; never called."""

    load_duration_ms = None

    def embed_queries(self, texts):
        raise RuntimeError("Keyword eval does not embed queries.")

    def embed_passages(self, texts):
        raise RuntimeError("Keyword eval does not embed passages.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run labelled triage cases and print P/R/F1.")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use multilingual-e5-small + Chroma instead of the offline keyword ranker.",
    )
    return run(parser.parse_args().real)


if __name__ == "__main__":
    raise SystemExit(main())
