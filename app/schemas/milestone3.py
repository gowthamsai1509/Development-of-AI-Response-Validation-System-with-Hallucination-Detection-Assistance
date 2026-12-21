from enum import Enum
from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from app.schemas.evaluation import (
    AgentVerdict,
    RetrievalEvidence,
    RelevanceDetail,
    AccuracyDetail,
    HallucinationDetail,
    VerdictType,
)


class CompletenessLevel(str, Enum):
    COMPLETE = "COMPLETE"
    PARTIALLY_COMPLETE = "PARTIALLY_COMPLETE"
    SUBSTANTIALLY_INCOMPLETE = "SUBSTANTIALLY_INCOMPLETE"


class QualityVerdict(str, Enum):
    PASS = "Pass"
    NEEDS_IMPROVEMENT = "Needs Improvement"
    FAIL = "Fail"


class CompletenessDetail(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    level: CompletenessLevel
    source_used: str = "Question Only"
    identified_requirements: List[str] = Field(default_factory=list)
    addressed_aspects: List[str] = Field(default_factory=list)
    partially_addressed_aspects: List[str] = Field(default_factory=list)
    missing_aspects: List[str] = Field(default_factory=list)
    reasoning: str
    flags: List[str] = Field(default_factory=list)


class VerdictDetail(BaseModel):
    quality_verdict: QualityVerdict
    legacy_verdict: VerdictType
    weighted_overall_score: float = Field(..., ge=0.0, le=1.0)
    weights: Dict[str, float] = Field(default_factory=dict)
    normalized_scores: Dict[str, float] = Field(default_factory=dict)
    dimension_contributions: Dict[str, float] = Field(default_factory=dict)
    critical_failures: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    major_issues: List[str] = Field(default_factory=list)
    consolidated_reasoning: str


class Milestone3EvaluationResult(BaseModel):
    submission_id: str
    response_id: Optional[str] = None
    question: str
    ai_response: str
    reference_answer: Optional[str] = None
    source_document: Optional[str] = None
    status: str = "SUCCESS"
    verdict: QualityVerdict
    legacy_verdict: VerdictType
    weighted_overall_score: float = Field(..., ge=0.0, le=1.0)
    dimension_scores: Dict[str, float] = Field(default_factory=dict)
    relevance_detail: RelevanceDetail
    accuracy_detail: AccuracyDetail
    hallucination_detail: HallucinationDetail
    completeness_detail: CompletenessDetail
    verdict_detail: VerdictDetail
    agent_analyses: List[AgentVerdict] = Field(default_factory=list)
    retrieved_evidences: List[RetrievalEvidence] = Field(default_factory=list)
    timestamp: datetime


class BatchRecordStatus(str, Enum):
    EVALUATED = "EVALUATED"
    INVALID = "INVALID"
    FAILED = "FAILED"


class BatchItemResult(BaseModel):
    row_number: int
    response_id: str
    question: str
    ai_response: str
    status: BatchRecordStatus
    error_message: Optional[str] = None
    relevance_score: Optional[float] = None
    accuracy_score: Optional[float] = None
    hallucination_score: Optional[float] = None
    completeness_score: Optional[float] = None
    weighted_overall_score: Optional[float] = None
    verdict: Optional[QualityVerdict] = None
    is_hallucinated: bool = False
    detail: Optional[Milestone3EvaluationResult] = None


class BatchSummaryStats(BaseModel):
    total_rows: int = 0
    valid_rows: int = 0
    evaluated_rows: int = 0
    invalid_rows: int = 0
    failed_rows: int = 0
    pass_count: int = 0
    needs_improvement_count: int = 0
    fail_count: int = 0
    hallucination_count: int = 0
    hallucination_frequency_pct: float = 0.0
    avg_relevance_score: float = 0.0
    avg_accuracy_score: float = 0.0
    avg_hallucination_score: float = 0.0
    avg_completeness_score: float = 0.0
    avg_overall_score: float = 0.0


class BatchJobResponse(BaseModel):
    batch_id: str
    filename: str
    status: str  # PROCESSING | COMPLETED | FAILED
    progress_pct: float = 0.0
    processed_rows: int = 0
    total_rows: int = 0
    created_at: datetime
    completed_at: Optional[datetime] = None
    summary: BatchSummaryStats = Field(default_factory=BatchSummaryStats)
    results: List[BatchItemResult] = Field(default_factory=list)
