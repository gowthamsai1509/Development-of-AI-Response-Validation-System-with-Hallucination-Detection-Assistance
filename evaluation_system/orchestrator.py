"""
Evaluation Orchestrator
=======================
Coordinates the Evaluation Input Module, RAG Reference Knowledge Base,
and the three Milestone 2 Judge Agents (Relevance, Accuracy, Hallucination Detection)
to produce a unified, evidence-backed evaluation result.
"""

import time
from typing import Dict, List, Optional

from evaluation_system.agents.accuracy_judge import AccuracyJudgeAgent
from evaluation_system.agents.hallucination_judge import HallucinationDetectionAgent
from evaluation_system.agents.relevance_judge import RelevanceJudgeAgent
from evaluation_system.input_module import EvaluationInputModule
from evaluation_system.llm_client import HybridLLMClient
from evaluation_system.rag.knowledge_base import RAGKnowledgeBase
from evaluation_system.schemas import (
    OrchestratedEvaluationResult,
    RetrievedChunk,
)


class EvaluationOrchestrator:
    """End-to-end orchestrator wiring Input Module -> RAG -> M2 Judge Agents."""

    def __init__(
        self,
        input_module: Optional[EvaluationInputModule] = None,
        knowledge_base: Optional[RAGKnowledgeBase] = None,
        relevance_judge: Optional[RelevanceJudgeAgent] = None,
        accuracy_judge: Optional[AccuracyJudgeAgent] = None,
        hallucination_judge: Optional[HallucinationDetectionAgent] = None,
        enable_llm: bool = True,
    ) -> None:
        self.llm_client = HybridLLMClient(enable_llm=enable_llm)
        self.input_module = input_module or EvaluationInputModule()
        self.knowledge_base = knowledge_base or RAGKnowledgeBase()
        self.relevance_judge = relevance_judge or RelevanceJudgeAgent(self.llm_client)
        self.accuracy_judge = accuracy_judge or AccuracyJudgeAgent(self.llm_client)
        self.hallucination_judge = hallucination_judge or HallucinationDetectionAgent(self.llm_client)

    def evaluate(
        self,
        question: str,
        ai_response: str,
        reference_answer: Optional[str] = None,
        context_hint: Optional[str] = None,
        top_k_chunks: int = 4,
        evaluation_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> OrchestratedEvaluationResult:
        """Run the complete evaluation pipeline and return structured agent outputs."""
        t0 = time.perf_counter()
        warnings: List[str] = []

        # 1. Normalize & validate via Evaluation Input Module
        eval_input = self.input_module.prepare(
            question=question,
            ai_response=ai_response,
            reference_answer=reference_answer,
            context_hint=context_hint,
            top_k_chunks=top_k_chunks,
            evaluation_id=evaluation_id,
            metadata=metadata,
        )

        # 2. Retrieve primary evidence chunks from RAG Knowledge Base using question
        primary_chunks = self.knowledge_base.retrieve(
            eval_input.question,
            top_k=eval_input.top_k_chunks,
        )

        # Supplemental retrieval on response terms when primary retrieval is sparse
        retrieved_chunks: List[RetrievedChunk] = list(primary_chunks)
        if len(retrieved_chunks) < 2:
            supp_chunks = self.knowledge_base.retrieve(
                f"{eval_input.question} {eval_input.ai_response[:200]}",
                top_k=eval_input.top_k_chunks,
            )
            seen_ids = {c.chunk_id for c in retrieved_chunks}
            for ch in supp_chunks:
                if ch.chunk_id not in seen_ids:
                    retrieved_chunks.append(ch)
                    seen_ids.add(ch.chunk_id)
            retrieved_chunks = retrieved_chunks[: eval_input.top_k_chunks]

        if not retrieved_chunks:
            warnings.append("No relevant RAG source chunks retrieved from Reference Knowledge Base.")

        # 3. Invoke M2.1 Relevance Judge Agent
        rel_in = self.input_module.to_relevance_input(eval_input)
        rel_out = self.relevance_judge.evaluate(rel_in)

        # 4. Invoke M2.2 Accuracy Judge Agent (uses reference_answer if given, else RAG chunks)
        acc_in = self.input_module.to_accuracy_input(eval_input, retrieved_chunks)
        acc_out = self.accuracy_judge.evaluate(acc_in)

        # 5. Invoke M2.3 Hallucination Detection Agent (RAG chunks as primary evidence)
        hal_in = self.input_module.to_hallucination_input(eval_input, retrieved_chunks)
        hal_out = self.hallucination_judge.evaluate(hal_in)

        # Coherence safeguard: an off-topic/unrelated response cannot be scored highly accurate
        if rel_out.score == 1 and acc_out.score >= 3:
            acc_out.score = 1
            acc_out.normalized_score = 0.0
            warnings.append("Accuracy capped because response was judged completely off-topic/unrelated.")

        # 6. Compute overall score and verdict
        faithfulness = 1.0 - hal_out.hallucination_rate
        overall_score = round(
            0.30 * rel_out.normalized_score
            + 0.40 * acc_out.normalized_score
            + 0.30 * faithfulness,
            3,
        )

        if rel_out.score >= 4 and acc_out.score >= 4 and not hal_out.hallucination_detected:
            overall_verdict = "PASS"
        elif rel_out.score <= 2 or acc_out.score <= 2 or hal_out.hallucination_rate >= 0.5:
            overall_verdict = "FAIL"
        else:
            overall_verdict = "PARTIAL"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return OrchestratedEvaluationResult(
            evaluation_id=eval_input.evaluation_id,
            question=eval_input.question,
            ai_response=eval_input.ai_response,
            reference_answer=eval_input.reference_answer,
            retrieved_chunks=retrieved_chunks,
            relevance=rel_out,
            accuracy=acc_out,
            hallucination=hal_out,
            overall_score=overall_score,
            overall_verdict=overall_verdict,
            latency_ms=latency_ms,
            warnings=warnings,
        )
