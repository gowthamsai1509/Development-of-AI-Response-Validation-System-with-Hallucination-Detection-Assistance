from typing import List, Optional
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database.connection import get_db
from app.database.models import EvaluationRecord
from app.schemas.submission import SubmissionRequest
from app.schemas.milestone3 import BatchJobResponse, Milestone3EvaluationResult
from app.agents.m3_orchestrator import Milestone3Orchestrator
from app.services.batch_evaluator import BatchEvaluationService

router = APIRouter(prefix="/api/m3", tags=["Milestone 3 - Completeness, Verdict & Batch"])

m3_orchestrator = Milestone3Orchestrator()
batch_service = BatchEvaluationService(orchestrator=m3_orchestrator)


@router.post("/evaluate", response_model=Milestone3EvaluationResult)
def evaluate_milestone3(
    submission: SubmissionRequest,
    response_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """
    Executes full Milestone 3 evaluation pipeline:
    Relevance + Accuracy + Hallucination Detection + Completeness + Weighted Verdict (Pass/Needs Improvement/Fail).
    """
    try:
        return m3_orchestrator.evaluate_submission(
            submission=submission,
            db=db,
            response_id=response_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Milestone 3 evaluation error: {str(exc)}")


@router.post("/batch/upload", response_model=BatchJobResponse)
async def upload_batch_csv(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Uploads a CSV of question-answer pairs, validates every row, evaluates all valid
    entries automatically through the Milestone 3 Orchestrator, and returns aggregated stats.
    """
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported for batch evaluation.")

    raw_bytes = await file.read()
    try:
        csv_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            csv_text = raw_bytes.decode("latin-1")
        except Exception:
            raise HTTPException(status_code=400, detail="Could not decode CSV file as UTF-8 or Latin-1.")

    try:
        job = batch_service.evaluate_csv_batch(
            csv_text=csv_text,
            filename=file.filename,
            db=db,
        )
        return job
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch evaluation failed: {str(exc)}")


@router.get("/batch/jobs")
def list_batch_jobs(limit: int = 20):
    return batch_service.list_jobs(limit=limit)


@router.get("/batch/jobs/{batch_id}", response_model=BatchJobResponse)
def get_batch_job(batch_id: str):
    job = batch_service.get_job(batch_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    return job


@router.get("/batch/sample-csv")
def download_sample_csv():
    sample_path = settings.RAW_DATA_DIR / "m3_batch_sample.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample CSV not found.")
    return FileResponse(
        str(sample_path),
        media_type="text/csv",
        filename="m3_batch_sample.csv",
    )


@router.get("/history", response_model=List[dict])
def get_m3_history(limit: int = 20, db: Session = Depends(get_db)):
    records = (
        db.query(EvaluationRecord)
        .order_by(EvaluationRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": r.id,
            "question": r.question,
            "verdict": r.verdict,
            "relevance_score": r.relevance_score,
            "accuracy_score": r.accuracy_score,
            "hallucination_score": r.hallucination_score,
            "completeness_score": r.completeness_score,
            "overall_score": r.overall_confidence_score,
            "created_at": r.created_at,
        }
        for r in records
    ]
