"""
Milestone 2 API Router (Evaluation Judge Agents & M2.4 Benchmark Validation)
Exposes the standalone `evaluation_system` orchestrator and 24-case consistency
validation suite directly through FastAPI.
"""

from dataclasses import asdict
from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from evaluation_system.orchestrator import EvaluationOrchestrator
from evaluation_system.schemas import OrchestratedEvaluationResult
from evaluation_system.validation.validator import BenchmarkValidator

router = APIRouter(prefix="/api/m2", tags=["Milestone 2 Judge Agents"])
_orchestrator = EvaluationOrchestrator()
_validator = BenchmarkValidator(_orchestrator)


class Milestone2EvaluateRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    ai_response: str = Field(..., min_length=1, description="AI-generated response to evaluate")
    reference_answer: Optional[str] = Field(
        default=None,
        description="Optional ground-truth reference answer; falls back to RAG chunks if omitted",
    )
    context_hint: Optional[str] = Field(default=None, description="Optional domain hint")
    top_k_chunks: int = Field(default=4, ge=1, le=20)


@router.post("/evaluate", response_model=OrchestratedEvaluationResult)
def evaluate_with_m2_judges(payload: Milestone2EvaluateRequest):
    """
    Run M2.1 Relevance Judge, M2.2 Accuracy Judge, and M2.3 Hallucination
    Detection Agent with RAG grounding and claim-level explanations.
    """
    try:
        return _orchestrator.evaluate(
            question=payload.question,
            ai_response=payload.ai_response,
            reference_answer=payload.reference_answer,
            context_hint=payload.context_hint,
            top_k_chunks=payload.top_k_chunks,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Milestone 2 evaluation error: {exc}")


@router.get("/validate")
def run_m2_benchmark_validation():
    """
    Run the M2.4 24-case TruthfulQA/SQuAD benchmark validation & consistency suite.
    """
    report = _validator.run()
    return asdict(report)
