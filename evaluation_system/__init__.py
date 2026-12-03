"""
Milestone 2 — Evaluation Judge Agents & Validation Package
"""

from evaluation_system.schemas import (
    EvaluationInput,
    RetrievedChunk,
    RelevanceLabel,
    RelevanceJudgeInput,
    RelevanceJudgeOutput,
    AccuracyLabel,
    ClaimAssessment,
    SupportingEvidence,
    AccuracyJudgeInput,
    AccuracyJudgeOutput,
    HallucinationStatus,
    ClaimStatus,
    FlaggedClaim,
    HallucinationJudgeInput,
    HallucinationJudgeOutput,
    OrchestratedEvaluationResult,
)
from evaluation_system.input_module import EvaluationInputModule
from evaluation_system.rag.knowledge_base import RAGKnowledgeBase
from evaluation_system.agents.relevance_judge import RelevanceJudgeAgent
from evaluation_system.agents.accuracy_judge import AccuracyJudgeAgent
from evaluation_system.agents.hallucination_judge import HallucinationDetectionAgent
from evaluation_system.orchestrator import EvaluationOrchestrator

__all__ = [
    "EvaluationInput",
    "RetrievedChunk",
    "RelevanceLabel",
    "RelevanceJudgeInput",
    "RelevanceJudgeOutput",
    "AccuracyLabel",
    "ClaimAssessment",
    "SupportingEvidence",
    "AccuracyJudgeInput",
    "AccuracyJudgeOutput",
    "HallucinationStatus",
    "ClaimStatus",
    "FlaggedClaim",
    "HallucinationJudgeInput",
    "HallucinationJudgeOutput",
    "OrchestratedEvaluationResult",
    "EvaluationInputModule",
    "RAGKnowledgeBase",
    "RelevanceJudgeAgent",
    "AccuracyJudgeAgent",
    "HallucinationDetectionAgent",
    "EvaluationOrchestrator",
]
