import uuid
import datetime
from typing import Optional, List
from sqlalchemy.orm import Session

from app.schemas.submission import SubmissionRequest
from app.schemas.evaluation import AgentVerdict, RetrievalEvidence
from app.schemas.milestone3 import Milestone3EvaluationResult
from app.agents.relevance_agent import RelevanceJudgeAgent
from app.agents.accuracy_agent import AccuracyJudgeAgent
from app.agents.hallucination_agent import HallucinationDetectionAgent
from app.agents.m3_completeness_agent import CompletenessJudgeAgentM3
from app.agents.m3_verdict_agent import VerdictAgentM3
from app.knowledge_base.retriever import RAGRetriever
from app.database.models import EvaluationRecord


class Milestone3Orchestrator:
    """
    Milestone 3 Evaluation Orchestrator.
    Reuses existing Milestone 1 & 2 modules (RAGRetriever, RelevanceJudgeAgent,
    AccuracyJudgeAgent, HallucinationDetectionAgent) without modifying them,
    and integrates CompletenessJudgeAgentM3 and VerdictAgentM3.
    """

    def __init__(self):
        self.retriever = RAGRetriever()
        self.relevance_agent = RelevanceJudgeAgent()
        self.accuracy_agent = AccuracyJudgeAgent()
        self.hallucination_agent = HallucinationDetectionAgent()
        self.completeness_agent = CompletenessJudgeAgentM3()
        self.verdict_agent = VerdictAgentM3()

    def evaluate_submission(
        self,
        submission: SubmissionRequest,
        db: Optional[Session] = None,
        submission_id: Optional[str] = None,
        response_id: Optional[str] = None,
    ) -> Milestone3EvaluationResult:
        sub_id = submission_id or str(uuid.uuid4())
        resp_id = response_id or sub_id[:8]

        # Step 1: Grounding Retrieval from Reference Knowledge Base
        retrieved_raw = self.retriever.retrieve(
            query=f"{submission.question} {submission.ai_response}",
            top_k=3,
        )

        retrieval_evidences: List[RetrievalEvidence] = []
        retrieved_context_parts: List[str] = []
        for item in retrieved_raw:
            evidence = RetrievalEvidence(
                chunk_id=item["chunk_id"],
                dataset=item["dataset"],
                score=item["similarity_score"],
                snippet=item["text"],
                metadata=item.get("metadata", {}),
            )
            retrieval_evidences.append(evidence)
            retrieved_context_parts.append(
                f"[{item['dataset']}: {item['title']}] {item['text']}"
            )
        retrieved_context_str = "\n\n".join(retrieved_context_parts)

        # Step 2: Run all 4 specialized judge agents
        rel_detail = self.relevance_agent.analyze_relevance(
            question=submission.question,
            ai_response=submission.ai_response,
        )
        acc_detail = self.accuracy_agent.analyze_accuracy(
            question=submission.question,
            ai_response=submission.ai_response,
            reference_answer=submission.reference_answer,
            retrieved_context=retrieved_context_str,
            source_document=submission.source_document,
        )
        hal_detail = self.hallucination_agent.analyze_hallucination(
            question=submission.question,
            ai_response=submission.ai_response,
            reference_answer=submission.reference_answer,
            retrieved_context=retrieved_context_str,
            source_document=submission.source_document,
        )
        com_detail = self.completeness_agent.analyze_completeness(
            question=submission.question,
            ai_response=submission.ai_response,
            reference_answer=submission.reference_answer,
            retrieved_context=retrieved_context_str,
            source_document=submission.source_document,
        )

        # Step 3: Weighted Verdict Synthesis (Pass / Needs Improvement / Fail)
        verdict_detail = self.verdict_agent.synthesize(
            relevance_score=rel_detail.score,
            accuracy_score=acc_detail.score,
            hallucination_score=hal_detail.hallucination_score,
            completeness_score=com_detail.score,
            relevance_detail=rel_detail,
            accuracy_detail=acc_detail,
            hallucination_detail=hal_detail,
            completeness_detail=com_detail,
        )

        agent_verdicts: List[AgentVerdict] = [
            AgentVerdict(
                agent_name=self.relevance_agent.name,
                dimension="relevance",
                score=rel_detail.score,
                reasoning=rel_detail.reasoning,
                flags=rel_detail.flags,
                metadata={
                    "level": rel_detail.level.value,
                    "matched_topics": rel_detail.matched_topics,
                    "missing_aspects": rel_detail.missing_aspects,
                },
            ),
            AgentVerdict(
                agent_name=self.accuracy_agent.name,
                dimension="accuracy",
                score=acc_detail.score,
                reasoning=acc_detail.reasoning,
                flags=acc_detail.flags,
                metadata={
                    "level": acc_detail.level.value,
                    "source_used": acc_detail.source_used,
                    "supporting_evidence": acc_detail.supporting_evidence,
                    "contradicting_evidence": acc_detail.contradicting_evidence,
                },
            ),
            AgentVerdict(
                agent_name=self.hallucination_agent.name,
                dimension="hallucination",
                score=hal_detail.hallucination_score,
                reasoning=hal_detail.reasoning,
                flags=hal_detail.flags,
                metadata={
                    "is_hallucinated": hal_detail.is_hallucinated,
                    "total_claims": hal_detail.total_claims,
                    "flagged_statements": hal_detail.flagged_statements,
                },
            ),
            AgentVerdict(
                agent_name=self.completeness_agent.name,
                dimension="completeness",
                score=com_detail.score,
                reasoning=com_detail.reasoning,
                flags=com_detail.flags,
                metadata={
                    "level": com_detail.level.value,
                    "source_used": com_detail.source_used,
                    "addressed_aspects": com_detail.addressed_aspects,
                    "missing_aspects": com_detail.missing_aspects,
                },
            ),
        ]

        now = datetime.datetime.now(datetime.timezone.utc)
        dimension_scores = {
            "relevance": rel_detail.score,
            "accuracy": acc_detail.score,
            "hallucination": hal_detail.hallucination_score,
            "groundedness": round(1.0 - hal_detail.hallucination_score, 3),
            "completeness": com_detail.score,
            "overall": verdict_detail.weighted_overall_score,
        }

        # Step 4: Persist in existing SQLite EvaluationRecord table
        if db is not None:
            record = EvaluationRecord(
                id=sub_id,
                question=submission.question,
                ai_response=submission.ai_response,
                reference_answer=submission.reference_answer,
                source_document=submission.source_document,
                status="EVALUATED",
                created_at=now.replace(tzinfo=None),
                retrieved_contexts=[e.model_dump() for e in retrieval_evidences],
                relevance_score=rel_detail.score,
                accuracy_score=acc_detail.score,
                hallucination_score=hal_detail.hallucination_score,
                completeness_score=com_detail.score,
                overall_confidence_score=verdict_detail.weighted_overall_score,
                verdict=verdict_detail.quality_verdict.value,
                agent_feedback={
                    "milestone": "M3",
                    "response_id": resp_id,
                    "agent_analyses": [a.model_dump() for a in agent_verdicts],
                    "relevance_detail": rel_detail.model_dump(),
                    "accuracy_detail": acc_detail.model_dump(),
                    "hallucination_detail": hal_detail.model_dump(),
                    "completeness_detail": com_detail.model_dump(),
                    "verdict_detail": verdict_detail.model_dump(),
                },
            )
            db.merge(record)
            db.commit()

        return Milestone3EvaluationResult(
            submission_id=sub_id,
            response_id=resp_id,
            question=submission.question,
            ai_response=submission.ai_response,
            reference_answer=submission.reference_answer,
            source_document=submission.source_document,
            status="SUCCESS",
            verdict=verdict_detail.quality_verdict,
            legacy_verdict=verdict_detail.legacy_verdict,
            weighted_overall_score=verdict_detail.weighted_overall_score,
            dimension_scores=dimension_scores,
            relevance_detail=rel_detail,
            accuracy_detail=acc_detail,
            hallucination_detail=hal_detail,
            completeness_detail=com_detail,
            verdict_detail=verdict_detail,
            agent_analyses=agent_verdicts,
            retrieved_evidences=retrieval_evidences,
            timestamp=now,
        )
