import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from app.config import settings
from app.database.models import EvaluationRecord

BATCH_STORAGE_DIR: Path = settings.PROCESSED_DATA_DIR / "m3_batches"


def _normalize_verdict(raw: Optional[str]) -> str:
    if not raw:
        return "Needs Improvement"
    val = str(raw).strip()
    if val in ("Pass", "PASSED"):
        return "Pass"
    if val in ("Needs Improvement",):
        return "Needs Improvement"
    if val in ("Fail", "SUSPECTED_HALLUCINATION", "FACTUALLY_INCORRECT", "OFF_TOPIC", "INCOMPLETE"):
        return "Fail"
    return val


def _score_bucket(score: float) -> str:
    if score < 0.25:
        return "0-25%"
    if score < 0.50:
        return "25-50%"
    if score < 0.75:
        return "50-75%"
    return "75-100%"


def _build_recommendations(
    total: int,
    avg_rel: float,
    avg_acc: float,
    avg_hal: float,
    avg_com: float,
    hall_count: int,
    omission_count: int,
    issue_counts: Dict[str, int],
) -> List[str]:
    if total == 0:
        return ["Run single or batch evaluations to generate data-driven improvement recommendations."]

    recs: List[str] = []
    if hall_count > 0 or avg_hal >= 0.25:
        pct = round((hall_count / total) * 100, 1)
        recs.append(
            f"Strengthen grounding & RAG retrieval: {hall_count}/{total} responses ({pct}%) contained "
            f"unsupported or contradicted claims (avg hallucination risk: {avg_hal * 100:.1f}%). "
            "Require citations to retrieved context and penalize unverified absolute claims."
        )
    if avg_acc < 0.70 or issue_counts.get("Low Accuracy", 0) > 0:
        recs.append(
            f"Improve factual accuracy (avg: {avg_acc * 100:.1f}%): expand verified reference coverage "
            "in the knowledge base and add fact-verification prompts before finalizing answers."
        )
    if omission_count > 0 or avg_com < 0.70:
        recs.append(
            f"Address incomplete answers (avg completeness: {avg_com * 100:.1f}%, {omission_count} response(s) "
            "with omitted details): prompt the AI system to break down multi-part questions and check all sub-questions."
        )
    if avg_rel < 0.70 or issue_counts.get("Off-Topic / Low Relevance", 0) > 0:
        recs.append(
            f"Tighten query alignment (avg relevance: {avg_rel * 100:.1f}%): instruct the AI system "
            "to stay focused on the submitted question and avoid tangential content."
        )
    if not recs:
        recs.append(
            "Overall response quality is strong across all dimensions. Continue monitoring new AI system versions "
            "with regression batches to maintain low hallucination rates."
        )
    return recs


class DashboardAnalyticsService:
    """
    Aggregates real evaluation records stored in SQLite and persisted batch JSON snapshots
    for the Evaluation Scoring Dashboard and structured PDF report export.
    """

    def load_batches(self) -> List[Dict[str, Any]]:
        batches: List[Dict[str, Any]] = []
        if not BATCH_STORAGE_DIR.exists():
            return batches
        for path in sorted(BATCH_STORAGE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    batches.append(json.load(f))
            except Exception:
                continue
        return batches

    def load_all_normalized_records(self, db: Session) -> List[Dict[str, Any]]:
        """
        Combines stored batch evaluation records (preserving batch_id & ai_system)
        plus any standalone single evaluations from SQLite.
        """
        records: List[Dict[str, Any]] = []
        seen_sub_ids = set()

        # 1. Load batch records so batch_id, friendly name, and ai_system are preserved
        batch_label_counts: Counter = Counter()
        for batch in self.load_batches():
            bid = batch.get("batch_id", "")
            fname = batch.get("filename", "")
            base_label = self._friendly_batch_name(fname)
            batch_label_counts[base_label] += 1
            friendly_name = (
                f"{base_label} #{batch_label_counts[base_label]}"
                if batch_label_counts[base_label] > 1
                else base_label
            )
            ai_sys = batch.get("ai_system") or self._infer_ai_system(fname)
            for item in batch.get("results", []):
                if item.get("status") != "EVALUATED":
                    continue
                detail = item.get("detail") or {}
                sub_id = detail.get("submission_id") or f"{bid}:{item.get('row_number')}"
                if sub_id in seen_sub_ids:
                    continue
                seen_sub_ids.add(sub_id)
                records.append(self._normalize_batch_item(item, detail, bid, friendly_name, ai_sys))

        # 2. Load standalone single evaluations from SQLite not already covered by a batch
        db_rows = db.query(EvaluationRecord).order_by(EvaluationRecord.created_at.desc()).all()
        for row in db_rows:
            if row.id in seen_sub_ids:
                continue
            if row.status != "EVALUATED":
                continue
            seen_sub_ids.add(row.id)
            fb = row.agent_feedback or {}
            rel = row.relevance_score if row.relevance_score is not None else 0.0
            acc = row.accuracy_score if row.accuracy_score is not None else 0.0
            hal = row.hallucination_score if row.hallucination_score is not None else 0.0
            com = row.completeness_score if row.completeness_score is not None else 0.0
            overall = row.overall_confidence_score if row.overall_confidence_score is not None else round(
                0.25 * rel + 0.35 * acc + 0.25 * (1.0 - hal) + 0.15 * com, 3
            )
            hal_detail = fb.get("hallucination_detail") or {}
            com_detail = fb.get("completeness_detail") or {}
            acc_detail = fb.get("accuracy_detail") or {}
            rel_detail = fb.get("relevance_detail") or {}
            verdict_detail = fb.get("verdict_detail") or {}
            flagged = hal_detail.get("flagged_statements") or []
            missing = com_detail.get("missing_aspects") or []
            unsupported_n = int(hal_detail.get("unsupported_claims") or 0)
            contradicted_n = int(hal_detail.get("contradicted_claims") or 0)

            records.append(
                {
                    "id": row.id,
                    "response_id": fb.get("response_id") or row.id[:8],
                    "batch_id": "single",
                    "batch_name": "Single Evaluation",
                    "ai_system": fb.get("ai_system") or "Single Submissions",
                    "question": row.question,
                    "ai_response": row.ai_response,
                    "reference_answer": row.reference_answer,
                    "relevance_score": round(float(rel), 3),
                    "accuracy_score": round(float(acc), 3),
                    "hallucination_score": round(float(hal), 3),
                    "completeness_score": round(float(com), 3),
                    "overall_score": round(float(overall), 3),
                    "verdict": _normalize_verdict(row.verdict),
                    "is_hallucinated": bool(hal_detail.get("is_hallucinated", hal >= 0.40 or len(flagged) > 0)),
                    "flagged_claims_count": len(flagged),
                    "unsupported_claims_count": unsupported_n,
                    "contradicted_claims_count": contradicted_n,
                    "missing_aspects_count": len(missing),
                    "flagged_statements": flagged,
                    "missing_aspects": missing,
                    "relevance_reasoning": rel_detail.get("reasoning", ""),
                    "accuracy_reasoning": acc_detail.get("reasoning", ""),
                    "hallucination_reasoning": hal_detail.get("reasoning", ""),
                    "completeness_reasoning": com_detail.get("reasoning", ""),
                    "consolidated_reasoning": verdict_detail.get("consolidated_reasoning", ""),
                    "supporting_evidence": acc_detail.get("supporting_evidence", []),
                    "created_at": row.created_at.isoformat() if row.created_at else "",
                }
            )

        return records

    @staticmethod
    def _friendly_batch_name(filename: str) -> str:
        low = (filename or "").lower()
        if "alpha" in low:
            return "System Alpha Evaluation"
        if "beta" in low:
            return "System Beta Evaluation"
        if "batch_sample" in low:
            return "Sample Benchmark Batch"
        if "batch_large" in low:
            return "Extended Benchmark Batch"
        if "perf_50" in low:
            return "Scalability Test (50 Rows)"
        stem = Path(filename).stem if filename else "Evaluation Batch"
        cleaned = re.sub(r"\bm[1-4][_\-\s]*", "", stem, flags=re.IGNORECASE)
        cleaned = re.sub(r"\(\d+\)", "", cleaned)
        cleaned = re.sub(r"[_\-]+", " ", cleaned).strip()
        return cleaned.title() if cleaned else "Evaluation Batch"

    @staticmethod
    def _infer_ai_system(filename: str) -> str:
        low = (filename or "").lower()
        if "alpha" in low:
            return "System Alpha (RAG Grounded)"
        if "beta" in low:
            return "System Beta (Baseline LLM)"
        if "batch_sample" in low:
            return "Benchmark Suite (Sample)"
        if "batch_large" in low:
            return "Benchmark Suite (Extended)"
        if "perf_50" in low:
            return "Performance Test Batch"
        stem = Path(filename).stem if filename else "Custom Upload"
        cleaned = re.sub(r"\bm[1-4][_\-\s]*", "", stem, flags=re.IGNORECASE)
        cleaned = re.sub(r"\(\d+\)", "", cleaned)
        cleaned = re.sub(r"[_\-]+", " ", cleaned).strip()
        return cleaned.title() if cleaned else "Custom Upload"

    @staticmethod
    def _normalize_batch_item(
        item: Dict[str, Any],
        detail: Dict[str, Any],
        batch_id: str,
        filename: str,
        ai_system: str,
    ) -> Dict[str, Any]:
        hal_detail = detail.get("hallucination_detail") or {}
        com_detail = detail.get("completeness_detail") or {}
        acc_detail = detail.get("accuracy_detail") or {}
        rel_detail = detail.get("relevance_detail") or {}
        verdict_detail = detail.get("verdict_detail") or {}
        flagged = hal_detail.get("flagged_statements") or []
        missing = com_detail.get("missing_aspects") or []

        return {
            "id": detail.get("submission_id") or f"{batch_id}:{item.get('row_number')}",
            "response_id": item.get("response_id") or f"ROW-{item.get('row_number', 0):03d}",
            "batch_id": batch_id,
            "batch_name": filename or batch_id[:8],
            "ai_system": item.get("ai_system") or ai_system,
            "question": item.get("question", ""),
            "ai_response": item.get("ai_response", ""),
            "reference_answer": detail.get("reference_answer"),
            "relevance_score": round(float(item.get("relevance_score") or 0.0), 3),
            "accuracy_score": round(float(item.get("accuracy_score") or 0.0), 3),
            "hallucination_score": round(float(item.get("hallucination_score") or 0.0), 3),
            "completeness_score": round(float(item.get("completeness_score") or 0.0), 3),
            "overall_score": round(float(item.get("weighted_overall_score") or 0.0), 3),
            "verdict": _normalize_verdict(item.get("verdict")),
            "is_hallucinated": bool(item.get("is_hallucinated", False)),
            "flagged_claims_count": len(flagged),
            "unsupported_claims_count": int(hal_detail.get("unsupported_claims") or 0),
            "contradicted_claims_count": int(hal_detail.get("contradicted_claims") or 0),
            "missing_aspects_count": len(missing),
            "flagged_statements": flagged,
            "missing_aspects": missing,
            "relevance_reasoning": rel_detail.get("reasoning", ""),
            "accuracy_reasoning": acc_detail.get("reasoning", ""),
            "hallucination_reasoning": hal_detail.get("reasoning", ""),
            "completeness_reasoning": com_detail.get("reasoning", ""),
            "consolidated_reasoning": verdict_detail.get("consolidated_reasoning", ""),
            "supporting_evidence": acc_detail.get("supporting_evidence", []),
            "created_at": detail.get("timestamp", ""),
        }

    def compute_dashboard(
        self,
        db: Session,
        verdict: Optional[str] = None,
        batch_id: Optional[str] = None,
        ai_system: Optional[str] = None,
        min_score: Optional[float] = None,
        max_score: Optional[float] = None,
        hallucinated_only: bool = False,
    ) -> Dict[str, Any]:
        all_records = self.load_all_normalized_records(db)

        # Available filter options (from all records before filtering)
        batches_map: Dict[str, str] = {}
        ai_systems = set()
        for r in all_records:
            batches_map[r["batch_id"]] = r["batch_name"]
            ai_systems.add(r["ai_system"])

        # Apply filters
        filtered = all_records
        if verdict and verdict.upper() != "ALL":
            filtered = [r for r in filtered if r["verdict"] == verdict]
        if batch_id and batch_id.upper() != "ALL":
            filtered = [r for r in filtered if r["batch_id"] == batch_id]
        if ai_system and ai_system.upper() != "ALL":
            filtered = [r for r in filtered if r["ai_system"] == ai_system]
        if min_score is not None:
            filtered = [r for r in filtered if r["overall_score"] >= min_score]
        if max_score is not None:
            filtered = [r for r in filtered if r["overall_score"] <= max_score]
        if hallucinated_only:
            filtered = [r for r in filtered if r["is_hallucinated"]]

        total = len(filtered)

        def _avg(key: str) -> float:
            return round(sum(r[key] for r in filtered) / total, 3) if total else 0.0

        def _pct(count: int) -> float:
            return round((count / total) * 100.0, 1) if total else 0.0

        pass_n = sum(1 for r in filtered if r["verdict"] == "Pass")
        ni_n = sum(1 for r in filtered if r["verdict"] == "Needs Improvement")
        fail_n = sum(1 for r in filtered if r["verdict"] == "Fail")
        hall_n = sum(1 for r in filtered if r["is_hallucinated"])
        omission_n = sum(1 for r in filtered if r["missing_aspects_count"] > 0)
        total_unsupported_claims = sum(r["unsupported_claims_count"] for r in filtered)
        total_contradicted_claims = sum(r["contradicted_claims_count"] for r in filtered)
        total_flagged_claims = sum(r["flagged_claims_count"] for r in filtered)

        # Score distributions for all 4 dimensions + overall
        buckets = ["0-25%", "25-50%", "50-75%", "75-100%"]
        distributions: Dict[str, Dict[str, int]] = {}
        for dim_name, key in [
            ("relevance", "relevance_score"),
            ("accuracy", "accuracy_score"),
            ("hallucination", "hallucination_score"),
            ("completeness", "completeness_score"),
            ("overall", "overall_score"),
        ]:
            counts = {b: 0 for b in buckets}
            for r in filtered:
                counts[_score_bucket(r[key])] += 1
            distributions[dim_name] = counts

        # Completeness omission distribution
        omission_dist = {"0 missing": 0, "1 missing": 0, "2 missing": 0, "3+ missing": 0}
        for r in filtered:
            m = r["missing_aspects_count"]
            if m == 0:
                omission_dist["0 missing"] += 1
            elif m == 1:
                omission_dist["1 missing"] += 1
            elif m == 2:
                omission_dist["2 missing"] += 1
            else:
                omission_dist["3+ missing"] += 1

        # Most frequent issues
        issue_counter: Counter = Counter()
        for r in filtered:
            if r["is_hallucinated"] or r["hallucination_score"] >= 0.40:
                issue_counter["Hallucinated / Unsupported Claims"] += 1
            if r["accuracy_score"] < 0.50:
                issue_counter["Low Accuracy"] += 1
            if r["missing_aspects_count"] > 0 or r["completeness_score"] < 0.60:
                issue_counter["Incomplete Response / Omissions"] += 1
            if r["relevance_score"] < 0.50:
                issue_counter["Off-Topic / Low Relevance"] += 1
            if r["contradicted_claims_count"] > 0:
                issue_counter["Direct Factual Contradiction"] += 1

        # Trends across batches
        batch_trends: List[Dict[str, Any]] = []
        trend_label_counts: Counter = Counter()
        for batch in self.load_batches():
            bid = batch.get("batch_id", "")
            fname = batch.get("filename", bid[:8])
            summary = batch.get("summary") or {}
            ev_rows = int(summary.get("evaluated_rows") or 0)
            if ev_rows == 0:
                continue
            base_label = self._friendly_batch_name(fname)
            trend_label_counts[base_label] += 1
            trend_label = (
                f"{base_label} #{trend_label_counts[base_label]}"
                if trend_label_counts[base_label] > 1
                else base_label
            )
            batch_trends.append(
                {
                    "batch_id": bid,
                    "label": trend_label,
                    "ai_system": self._infer_ai_system(fname),
                    "created_at": batch.get("created_at", ""),
                    "evaluated_rows": ev_rows,
                    "avg_overall": round(float(summary.get("avg_overall_score") or 0.0), 3),
                    "avg_relevance": round(float(summary.get("avg_relevance_score") or 0.0), 3),
                    "avg_accuracy": round(float(summary.get("avg_accuracy_score") or 0.0), 3),
                    "avg_hallucination": round(float(summary.get("avg_hallucination_score") or 0.0), 3),
                    "avg_completeness": round(float(summary.get("avg_completeness_score") or 0.0), 3),
                    "pass_count": int(summary.get("pass_count") or 0),
                    "needs_improvement_count": int(summary.get("needs_improvement_count") or 0),
                    "fail_count": int(summary.get("fail_count") or 0),
                    "hallucination_rate_pct": round(float(summary.get("hallucination_frequency_pct") or 0.0), 1),
                }
            )

        # AI System comparison summary
        by_system: Dict[str, List[Dict[str, Any]]] = {}
        for r in all_records:
            by_system.setdefault(r["ai_system"], []).append(r)

        ai_system_comparison: List[Dict[str, Any]] = []
        for sys_name, sys_rows in sorted(by_system.items()):
            n = len(sys_rows)
            p_n = sum(1 for x in sys_rows if x["verdict"] == "Pass")
            ni_s = sum(1 for x in sys_rows if x["verdict"] == "Needs Improvement")
            f_n = sum(1 for x in sys_rows if x["verdict"] == "Fail")
            h_n = sum(1 for x in sys_rows if x["is_hallucinated"])
            ai_system_comparison.append(
                {
                    "ai_system": sys_name,
                    "total_evaluated": n,
                    "pass_count": p_n,
                    "pass_rate_pct": round((p_n / n) * 100.0, 1),
                    "needs_improvement_count": ni_s,
                    "fail_count": f_n,
                    "hallucination_count": h_n,
                    "hallucination_rate_pct": round((h_n / n) * 100.0, 1),
                    "avg_relevance": round(sum(x["relevance_score"] for x in sys_rows) / n, 3),
                    "avg_accuracy": round(sum(x["accuracy_score"] for x in sys_rows) / n, 3),
                    "avg_hallucination": round(sum(x["hallucination_score"] for x in sys_rows) / n, 3),
                    "avg_completeness": round(sum(x["completeness_score"] for x in sys_rows) / n, 3),
                    "avg_overall": round(sum(x["overall_score"] for x in sys_rows) / n, 3),
                }
            )

        avg_rel = _avg("relevance_score")
        avg_acc = _avg("accuracy_score")
        avg_hal = _avg("hallucination_score")
        avg_com = _avg("completeness_score")
        avg_ov = _avg("overall_score")

        recommendations = _build_recommendations(
            total=total,
            avg_rel=avg_rel,
            avg_acc=avg_acc,
            avg_hal=avg_hal,
            avg_com=avg_com,
            hall_count=hall_n,
            omission_count=omission_n,
            issue_counts=dict(issue_counter),
        )

        return {
            "summary": {
                "total_evaluated": total,
                "pass_count": pass_n,
                "pass_pct": _pct(pass_n),
                "needs_improvement_count": ni_n,
                "needs_improvement_pct": _pct(ni_n),
                "fail_count": fail_n,
                "fail_pct": _pct(fail_n),
                "hallucination_count": hall_n,
                "hallucination_frequency_pct": _pct(hall_n),
                "total_flagged_claims": total_flagged_claims,
                "total_unsupported_claims": total_unsupported_claims,
                "total_contradicted_claims": total_contradicted_claims,
                "responses_with_omissions": omission_n,
                "omission_rate_pct": _pct(omission_n),
                "avg_relevance_score": avg_rel,
                "avg_accuracy_score": avg_acc,
                "avg_hallucination_score": avg_hal,
                "avg_completeness_score": avg_com,
                "avg_overall_score": avg_ov,
            },
            "distributions": distributions,
            "omission_distribution": omission_dist,
            "top_issues": [
                {"issue": k, "count": v, "pct": _pct(v)}
                for k, v in issue_counter.most_common()
            ],
            "batch_trends": batch_trends,
            "ai_system_comparison": ai_system_comparison,
            "recommendations": recommendations,
            "filters": {
                "batches": [{"id": bid, "name": bname} for bid, bname in batches_map.items()],
                "ai_systems": sorted(list(ai_systems)),
            },
            "records": filtered,
        }
