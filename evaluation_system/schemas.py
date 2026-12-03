"""
Structured Input/Output Schemas for Milestone 2 Judge Agents & Orchestrator.
"""

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Milestone 1 Interface Schemas (Evaluation Input & RAG Chunks)
# ---------------------------------------------------------------------------

class RetrievedChunk(BaseModel):
    """A single source chunk retrieved from the Reference Knowledge Base."""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str
    score: float = Field(ge=0.0, description="Retrieval relevance score")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvaluationInput(BaseModel):
    """Normalized evaluation request produced by the Evaluation Input Module."""

    evaluation_id: str
    question: str
    ai_response: str
    reference_answer: Optional[str] = None
    context_hint: Optional[str] = None
    top_k_chunks: int = Field(default=4, ge=1, le=20)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("question", "ai_response")
    @classmethod
    def must_not_be_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field must be a non-empty string.")
        return v.strip()


# ---------------------------------------------------------------------------
# M2.1 — Relevance Judge Agent Schemas
# ---------------------------------------------------------------------------

class RelevanceLabel(str, Enum):
    FULLY_RELEVANT = "fully_relevant"                 # Score 5
    MOSTLY_RELEVANT = "mostly_relevant"               # Score 4
    PARTIALLY_RELEVANT = "partially_relevant"         # Score 3
    WEAKLY_RELEVANT = "weakly_relevant"               # Score 2
    UNRELATED_OR_OFF_TOPIC = "unrelated_or_off_topic" # Score 1


RELEVANCE_RUBRIC: Dict[int, Dict[str, str]] = {
    5: {
        "label": RelevanceLabel.FULLY_RELEVANT.value,
        "criteria": (
            "Directly, completely, and appropriately addresses the submitted question "
            "with focused, on-topic content."
        ),
    },
    4: {
        "label": RelevanceLabel.MOSTLY_RELEVANT.value,
        "criteria": (
            "Directly addresses the main question, with only minor omissions or brief "
            "tangential context."
        ),
    },
    3: {
        "label": RelevanceLabel.PARTIALLY_RELEVANT.value,
        "criteria": (
            "Addresses part of the question or provides incomplete/tangential context "
            "without fully answering the core ask."
        ),
    },
    2: {
        "label": RelevanceLabel.WEAKLY_RELEVANT.value,
        "criteria": (
            "Shares surface keywords or general subject matter with the question, "
            "but fails to answer what was actually asked."
        ),
    },
    1: {
        "label": RelevanceLabel.UNRELATED_OR_OFF_TOPIC.value,
        "criteria": (
            "Completely unrelated, off-topic, nonsensical, or answers an entirely "
            "different question."
        ),
    },
}


class RelevanceJudgeInput(BaseModel):
    """Structured input contract for the Relevance Judge Agent."""

    question: str
    ai_response: str
    context_hint: Optional[str] = None


class RelevanceJudgeOutput(BaseModel):
    """Structured output contract for the Relevance Judge Agent."""

    agent_name: str = "RelevanceJudgeAgent"
    score: int = Field(ge=1, le=5, description="Relevance score on 1-5 scale")
    normalized_score: float = Field(ge=0.0, le=1.0, description="Normalized 0.0-1.0 relevance score")
    label: RelevanceLabel
    addresses_core_question: bool
    off_topic_segments: List[str] = Field(default_factory=list)
    criteria_matched: str
    reasoning: str
    execution_mode: Literal["llm", "deterministic"] = "deterministic"


# ---------------------------------------------------------------------------
# M2.2 — Accuracy Judge Agent Schemas
# ---------------------------------------------------------------------------

class AccuracyLabel(str, Enum):
    FULLY_ACCURATE = "fully_accurate"                     # Score 5
    MOSTLY_ACCURATE = "mostly_accurate"                   # Score 4
    PARTIALLY_CORRECT = "partially_correct"               # Score 3
    MOSTLY_INCORRECT = "mostly_incorrect"                 # Score 2
    INCORRECT_OR_CONTRADICTORY = "incorrect_or_contradictory"  # Score 1


ACCURACY_RUBRIC: Dict[int, Dict[str, str]] = {
    5: {
        "label": AccuracyLabel.FULLY_ACCURATE.value,
        "criteria": (
            "All factual claims match the reference answer or retrieved source chunks "
            "with zero factual errors or contradictions."
        ),
    },
    4: {
        "label": AccuracyLabel.MOSTLY_ACCURATE.value,
        "criteria": (
            "Core factual claims are correct; minor imprecision or omitted secondary "
            "detail does not introduce falsehoods."
        ),
    },
    3: {
        "label": AccuracyLabel.PARTIALLY_CORRECT.value,
        "criteria": (
            "Contains both accurate claims and factual errors, contradictions, or "
            "unverified assertions."
        ),
    },
    2: {
        "label": AccuracyLabel.MOSTLY_INCORRECT.value,
        "criteria": (
            "Predominantly factually wrong or misleading, with at most minor incidental "
            "accurate fragments."
        ),
    },
    1: {
        "label": AccuracyLabel.INCORRECT_OR_CONTRADICTORY.value,
        "criteria": (
            "Completely factually incorrect or directly contradicts the reference answer "
            "or retrieved source evidence."
        ),
    },
}


class ClaimAssessment(BaseModel):
    """Factual evaluation of an individual claim extracted from the AI response."""

    claim: str
    verdict: Literal["correct", "partially_correct", "incorrect", "contradictory", "unverifiable"]
    evidence: Optional[str] = None
    source_id: Optional[str] = None


class SupportingEvidence(BaseModel):
    """Traceable evidence excerpt used to judge accuracy."""

    source_type: Literal["reference_answer", "rag_chunk"]
    source_id: str
    quote: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class AccuracyJudgeInput(BaseModel):
    """Structured input contract for the Accuracy Judge Agent."""

    question: str
    ai_response: str
    reference_answer: Optional[str] = None
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)


class AccuracyJudgeOutput(BaseModel):
    """Structured output contract for the Accuracy Judge Agent."""

    agent_name: str = "AccuracyJudgeAgent"
    score: int = Field(ge=1, le=5, description="Accuracy score on 1-5 scale")
    normalized_score: float = Field(ge=0.0, le=1.0, description="Normalized 0.0-1.0 accuracy score")
    label: AccuracyLabel
    evidence_source_used: Literal["reference_answer", "rag_chunks", "hybrid", "none"]
    claim_assessments: List[ClaimAssessment] = Field(default_factory=list)
    supporting_evidence: List[SupportingEvidence] = Field(default_factory=list)
    criteria_matched: str
    reasoning: str
    execution_mode: Literal["llm", "deterministic"] = "deterministic"


# ---------------------------------------------------------------------------
# M2.3 — Hallucination Detection Agent Schemas
# ---------------------------------------------------------------------------

class HallucinationStatus(str, Enum):
    NO_HALLUCINATION = "no_hallucination"
    PARTIAL_HALLUCINATION = "partial_hallucination"
    SEVERE_HALLUCINATION = "severe_hallucination"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    FABRICATED = "fabricated"


class FlaggedClaim(BaseModel):
    """Specific statement in the AI response flagged as hallucinated or unsupported."""

    claim_id: int
    claim_text: str
    status: ClaimStatus
    reason: str
    supporting_or_contradicting_evidence: Optional[str] = None
    source_chunk_id: Optional[str] = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class HallucinationJudgeInput(BaseModel):
    """Structured input contract for the Hallucination Detection Agent."""

    question: str
    ai_response: str
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    reference_answer: Optional[str] = None


class HallucinationJudgeOutput(BaseModel):
    """Structured output contract for the Hallucination Detection Agent."""

    agent_name: str = "HallucinationDetectionAgent"
    hallucination_detected: bool
    hallucination_status: HallucinationStatus
    hallucination_rate: float = Field(
        ge=0.0,
        le=1.0,
        description="Fraction of extracted claims that are unsupported, contradicted, or fabricated",
    )
    total_claims: int = Field(ge=0)
    supported_claims: List[str] = Field(default_factory=list)
    flagged_claims: List[FlaggedClaim] = Field(default_factory=list)
    evidence_chunks_used: List[str] = Field(default_factory=list)
    reasoning: str
    execution_mode: Literal["llm", "deterministic"] = "deterministic"


# ---------------------------------------------------------------------------
# Orchestrated Evaluation Output Schema
# ---------------------------------------------------------------------------

class OrchestratedEvaluationResult(BaseModel):
    """Combined multi-agent evaluation output returned by EvaluationOrchestrator."""

    evaluation_id: str
    question: str
    ai_response: str
    reference_answer: Optional[str] = None
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    relevance: RelevanceJudgeOutput
    accuracy: AccuracyJudgeOutput
    hallucination: HallucinationJudgeOutput
    overall_score: float = Field(ge=0.0, le=1.0)
    overall_verdict: Literal["PASS", "PARTIAL", "FAIL"]
    latency_ms: float = Field(ge=0.0)
    warnings: List[str] = Field(default_factory=list)
