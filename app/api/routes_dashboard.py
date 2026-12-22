from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.services.batch_evaluator import BatchEvaluationService
from app.services.dashboard_service import DashboardAnalyticsService
from app.services.pdf_report_service import PDFReportService

router = APIRouter(prefix="/api/dashboard", tags=["Analytics Dashboard & PDF Reports"])

dashboard_service = DashboardAnalyticsService()
pdf_service = PDFReportService()
batch_service = BatchEvaluationService()


@router.get("/overview")
def get_dashboard_overview(
    verdict: Optional[str] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
    ai_system: Optional[str] = Query(default=None),
    min_score: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    max_score: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    hallucinated_only: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """
    Returns aggregated evaluation analytics, score distributions, hallucination stats,
    omission stats, batch trends, AI system comparisons, recommendations, and filtered records.
    All values are calculated dynamically from stored SQLite and batch records.
    """
    return dashboard_service.compute_dashboard(
        db=db,
        verdict=verdict,
        batch_id=batch_id,
        ai_system=ai_system,
        min_score=min_score,
        max_score=max_score,
        hallucinated_only=hallucinated_only,
    )


@router.get("/report/pdf")
def export_dashboard_pdf(
    verdict: Optional[str] = Query(default=None),
    batch_id: Optional[str] = Query(default=None),
    ai_system: Optional[str] = Query(default=None),
    min_score: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    max_score: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    hallucinated_only: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """
    Generates and downloads a structured PDF evaluation summary report matching
    the active dashboard filters and stored evaluation data.
    """
    data = dashboard_service.compute_dashboard(
        db=db,
        verdict=verdict,
        batch_id=batch_id,
        ai_system=ai_system,
        min_score=min_score,
        max_score=max_score,
        hallucinated_only=hallucinated_only,
    )
    parts = []
    if ai_system and ai_system.upper() != "ALL":
        parts.append(f"AI System: {ai_system}")
    if batch_id and batch_id.upper() != "ALL":
        parts.append(f"Batch: {batch_id[:8]}")
    if verdict and verdict.upper() != "ALL":
        parts.append(f"Verdict: {verdict}")
    if hallucinated_only:
        parts.append("Hallucinated Only")
    scope_label = " | ".join(parts) if parts else "All Stored Evaluations"

    pdf_bytes = pdf_service.generate_dashboard_report_pdf(data, filter_label=scope_label)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="evaluation_summary_report.pdf"'},
    )


@router.get("/batch/{batch_id}/report/pdf")
def export_batch_pdf(batch_id: str):
    """
    Generates and downloads a structured PDF summary report for a specific batch evaluation job.
    """
    job = batch_service.get_job(batch_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    pdf_bytes = pdf_service.generate_batch_report_pdf(job.model_dump(mode="json"))
    safe_name = f"batch_report_{batch_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )
