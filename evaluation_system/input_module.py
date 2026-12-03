"""
Evaluation Input Module (Milestone 1 Interface)
================================================
Validates, normalizes, and packages incoming question-response pairs and
optional reference answers into structured contracts consumed by the
Evaluation Orchestrator and Judge Agents.
"""

import re
import uuid
from typing import Any, Dict, List, Optional

from evaluation_system.schemas import (
    AccuracyJudgeInput,
    EvaluationInput,
    HallucinationJudgeInput,
    RelevanceJudgeInput,
    RetrievedChunk,
)


def _normalize_text(text: str) -> str:
    """Collapse excessive whitespace while preserving sentence structure."""
    if not text:
        return ""
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


class EvaluationInputModule:
    """Validates and prepares evaluation inputs for downstream judge agents."""

    def prepare(
        self,
        question: str,
        ai_response: str,
        reference_answer: Optional[str] = None,
        context_hint: Optional[str] = None,
        top_k_chunks: int = 4,
        evaluation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EvaluationInput:
        """Normalize raw evaluation parameters and validate required fields."""
        norm_question = _normalize_text(question)
        norm_response = _normalize_text(ai_response)
        norm_ref = _normalize_text(reference_answer) if reference_answer else None
        norm_hint = _normalize_text(context_hint) if context_hint else None

        if not norm_question:
            raise ValueError("EvaluationInputModule: 'question' cannot be empty.")
        if not norm_response:
            raise ValueError("EvaluationInputModule: 'ai_response' cannot be empty.")

        return EvaluationInput(
            evaluation_id=evaluation_id or f"eval-{uuid.uuid4().hex[:10]}",
            question=norm_question,
            ai_response=norm_response,
            reference_answer=norm_ref if norm_ref else None,
            context_hint=norm_hint if norm_hint else None,
            top_k_chunks=max(1, min(int(top_k_chunks), 20)),
            metadata=metadata or {},
        )

    @staticmethod
    def to_relevance_input(eval_input: EvaluationInput) -> RelevanceJudgeInput:
        return RelevanceJudgeInput(
            question=eval_input.question,
            ai_response=eval_input.ai_response,
            context_hint=eval_input.context_hint,
        )

    @staticmethod
    def to_accuracy_input(
        eval_input: EvaluationInput,
        retrieved_chunks: List[RetrievedChunk],
    ) -> AccuracyJudgeInput:
        return AccuracyJudgeInput(
            question=eval_input.question,
            ai_response=eval_input.ai_response,
            reference_answer=eval_input.reference_answer,
            retrieved_chunks=retrieved_chunks,
        )

    @staticmethod
    def to_hallucination_input(
        eval_input: EvaluationInput,
        retrieved_chunks: List[RetrievedChunk],
    ) -> HallucinationJudgeInput:
        return HallucinationJudgeInput(
            question=eval_input.question,
            ai_response=eval_input.ai_response,
            retrieved_chunks=retrieved_chunks,
            reference_answer=eval_input.reference_answer,
        )
