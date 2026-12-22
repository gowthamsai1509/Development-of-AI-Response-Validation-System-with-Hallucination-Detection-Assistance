import csv
import io
import json
import os
import uuid
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.config import settings
from app.schemas.submission import SubmissionRequest
from app.schemas.milestone3 import (
    BatchItemResult,
    BatchJobResponse,
    BatchRecordStatus,
    BatchSummaryStats,
    QualityVerdict,
)
from app.agents.m3_orchestrator import Milestone3Orchestrator

BATCH_STORAGE_DIR: Path = settings.PROCESSED_DATA_DIR / "m3_batches"
os.makedirs(BATCH_STORAGE_DIR, exist_ok=True)

# Flexible header aliases so users can upload standard CSVs easily
HEADER_ALIASES = {
    "response_id": ["response_id", "id", "row_id", "case_id", "item_id"],
    "question": ["question", "prompt", "query", "user_question"],
    "ai_response": ["ai_response", "response", "answer", "model_response", "generated_response", "ai_answer"],
    "reference_answer": ["reference_answer", "reference", "ground_truth", "expected_answer", "gold_answer"],
    "source_document": ["source_document", "source", "context", "document", "reference_material"],
    "ai_system": ["ai_system", "model", "system", "source_model", "assistant"],
}


class BatchEvaluationService:
    """
    Milestone 3.4 - Batch Evaluation Module
    Parses and validates CSV uploads, evaluates every valid row through the
    Milestone 3 Orchestrator, handles invalid/malformed records gracefully,
    tracks job progress, computes aggregate statistics, and persists job snapshots.
    """

    def __init__(self, orchestrator: Optional[Milestone3Orchestrator] = None):
        self.orchestrator = orchestrator or Milestone3Orchestrator()
        self._jobs: Dict[str, BatchJobResponse] = {}
        os.makedirs(BATCH_STORAGE_DIR, exist_ok=True)

    @staticmethod
    def _resolve_column_map(fieldnames: List[str]) -> Dict[str, Optional[str]]:
        normalized = {f.strip().lower(): f for f in fieldnames if f}
        col_map: Dict[str, Optional[str]] = {}
        for canonical, aliases in HEADER_ALIASES.items():
            matched = None
            for alias in aliases:
                if alias in normalized:
                    matched = normalized[alias]
                    break
            col_map[canonical] = matched
        return col_map

    def parse_csv(self, csv_text: str) -> Tuple[List[Dict[str, Optional[str]]], Dict[str, Optional[str]]]:
        cleaned = csv_text.lstrip("\ufeff").strip()
        if not cleaned:
            raise ValueError("Uploaded CSV file is empty.")

        reader = csv.DictReader(io.StringIO(cleaned))
        if not reader.fieldnames:
            raise ValueError("CSV file is missing header row.")

        col_map = self._resolve_column_map(list(reader.fieldnames))
        if not col_map["question"] or not col_map["ai_response"]:
            raise ValueError(
                "CSV must contain required columns: 'question' and 'ai_response' "
                f"(found headers: {reader.fieldnames})."
            )

        rows: List[Dict[str, Optional[str]]] = []
        for idx, raw_row in enumerate(reader, start=1):
            # Skip completely blank lines
            if not raw_row or all(not str(v or "").strip() for v in raw_row.values()):
                continue
            rows.append(
                {
                    "row_number": str(idx),
                    "response_id": (raw_row.get(col_map["response_id"]) or "").strip()
                    if col_map["response_id"]
                    else f"ROW-{idx:03d}",
                    "question": (raw_row.get(col_map["question"]) or "").strip(),
                    "ai_response": (raw_row.get(col_map["ai_response"]) or "").strip(),
                    "reference_answer": (raw_row.get(col_map["reference_answer"]) or "").strip() or None
                    if col_map["reference_answer"]
                    else None,
                    "source_document": (raw_row.get(col_map["source_document"]) or "").strip() or None
                    if col_map["source_document"]
                    else None,
                }
            )

        if not rows:
            raise ValueError("CSV file contains headers but no data rows.")
        return rows, col_map

    @staticmethod
    def _compute_summary(results: List[BatchItemResult]) -> BatchSummaryStats:
        total = len(results)
        evaluated = [r for r in results if r.status == BatchRecordStatus.EVALUATED]
        invalid = [r for r in results if r.status == BatchRecordStatus.INVALID]
        failed = [r for r in results if r.status == BatchRecordStatus.FAILED]

        n_eval = len(evaluated)
        pass_count = sum(1 for r in evaluated if r.verdict == QualityVerdict.PASS)
        ni_count = sum(1 for r in evaluated if r.verdict == QualityVerdict.NEEDS_IMPROVEMENT)
        fail_count = sum(1 for r in evaluated if r.verdict == QualityVerdict.FAIL)
        hall_count = sum(1 for r in evaluated if r.is_hallucinated)

        def _avg(vals: List[float]) -> float:
            return round(sum(vals) / len(vals), 3) if vals else 0.0

        return BatchSummaryStats(
            total_rows=total,
            valid_rows=n_eval + len(failed),
            evaluated_rows=n_eval,
            invalid_rows=len(invalid),
            failed_rows=len(failed),
            pass_count=pass_count,
            needs_improvement_count=ni_count,
            fail_count=fail_count,
            hallucination_count=hall_count,
            hallucination_frequency_pct=round((hall_count / n_eval) * 100.0, 1) if n_eval else 0.0,
            avg_relevance_score=_avg([r.relevance_score for r in evaluated if r.relevance_score is not None]),
            avg_accuracy_score=_avg([r.accuracy_score for r in evaluated if r.accuracy_score is not None]),
            avg_hallucination_score=_avg([r.hallucination_score for r in evaluated if r.hallucination_score is not None]),
            avg_completeness_score=_avg([r.completeness_score for r in evaluated if r.completeness_score is not None]),
            avg_overall_score=_avg([r.weighted_overall_score for r in evaluated if r.weighted_overall_score is not None]),
        )

    def _save_job(self, job: BatchJobResponse) -> None:
        self._jobs[job.batch_id] = job
        path = BATCH_STORAGE_DIR / f"{job.batch_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(job.model_dump(mode="json"), f, indent=2)

    def evaluate_csv_batch(
        self,
        csv_text: str,
        filename: str = "uploaded.csv",
        db: Optional[Session] = None,
    ) -> BatchJobResponse:
        rows, _ = self.parse_csv(csv_text)
        batch_id = str(uuid.uuid4())
        now = datetime.datetime.now(datetime.timezone.utc)

        job = BatchJobResponse(
            batch_id=batch_id,
            filename=filename,
            status="PROCESSING",
            progress_pct=0.0,
            processed_rows=0,
            total_rows=len(rows),
            created_at=now,
            summary=BatchSummaryStats(total_rows=len(rows)),
            results=[],
        )
        self._jobs[batch_id] = job

        results: List[BatchItemResult] = []
        for idx, row in enumerate(rows, start=1):
            row_num = int(row["row_number"] or idx)
            resp_id = (row["response_id"] or f"ROW-{row_num:03d}").strip()
            q = (row["question"] or "").strip()
            a = (row["ai_response"] or "").strip()

            # Validate row before running agents
            try:
                sub_req = SubmissionRequest(
                    question=q,
                    ai_response=a,
                    reference_answer=row["reference_answer"],
                    source_document=row["source_document"],
                )
            except Exception as val_err:
                results.append(
                    BatchItemResult(
                        row_number=row_num,
                        response_id=resp_id,
                        question=q or "(missing question)",
                        ai_response=a or "(missing response)",
                        status=BatchRecordStatus.INVALID,
                        error_message=f"Validation error: {str(val_err)}",
                    )
                )
                job.processed_rows = idx
                job.progress_pct = round((idx / len(rows)) * 100.0, 1)
                continue

            # Evaluate row safely so one error never aborts the batch
            try:
                eval_res = self.orchestrator.evaluate_submission(
                    submission=sub_req,
                    db=db,
                    response_id=resp_id,
                )
                results.append(
                    BatchItemResult(
                        row_number=row_num,
                        response_id=resp_id,
                        question=sub_req.question,
                        ai_response=sub_req.ai_response,
                        status=BatchRecordStatus.EVALUATED,
                        relevance_score=eval_res.relevance_detail.score,
                        accuracy_score=eval_res.accuracy_detail.score,
                        hallucination_score=eval_res.hallucination_detail.hallucination_score,
                        completeness_score=eval_res.completeness_detail.score,
                        weighted_overall_score=eval_res.weighted_overall_score,
                        verdict=eval_res.verdict,
                        is_hallucinated=eval_res.hallucination_detail.is_hallucinated,
                        detail=eval_res,
                    )
                )
            except Exception as eval_err:
                results.append(
                    BatchItemResult(
                        row_number=row_num,
                        response_id=resp_id,
                        question=sub_req.question,
                        ai_response=sub_req.ai_response,
                        status=BatchRecordStatus.FAILED,
                        error_message=f"Evaluation failure: {str(eval_err)}",
                    )
                )

            job.processed_rows = idx
            job.progress_pct = round((idx / len(rows)) * 100.0, 1)

        job.results = results
        job.summary = self._compute_summary(results)
        job.status = "COMPLETED"
        job.progress_pct = 100.0
        job.completed_at = datetime.datetime.now(datetime.timezone.utc)
        self._save_job(job)
        return job

    def get_job(self, batch_id: str) -> Optional[BatchJobResponse]:
        if batch_id in self._jobs:
            return self._jobs[batch_id]
        path = BATCH_STORAGE_DIR / f"{batch_id}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            job = BatchJobResponse(**data)
            self._jobs[batch_id] = job
            return job
        return None

    def list_jobs(self, limit: int = 20) -> List[Dict]:
        items: Dict[str, BatchJobResponse] = dict(self._jobs)
        if BATCH_STORAGE_DIR.exists():
            for file_path in sorted(BATCH_STORAGE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                bid = file_path.stem
                if bid not in items:
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            items[bid] = BatchJobResponse(**json.load(f))
                    except Exception:
                        continue
        sorted_jobs = sorted(items.values(), key=lambda j: j.created_at, reverse=True)[:limit]
        return [
            {
                "batch_id": j.batch_id,
                "filename": j.filename,
                "status": j.status,
                "progress_pct": j.progress_pct,
                "created_at": j.created_at,
                "summary": j.summary.model_dump(),
            }
            for j in sorted_jobs
        ]
