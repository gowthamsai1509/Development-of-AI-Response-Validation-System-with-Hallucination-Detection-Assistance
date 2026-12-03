"""
Automated Pytest Suite for Milestone 2 (M2.1, M2.2, M2.3, M2.4 & Orchestrator)
"""

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from evaluation_system.input_module import EvaluationInputModule
from evaluation_system.orchestrator import EvaluationOrchestrator
from evaluation_system.rag.knowledge_base import RAGKnowledgeBase
from evaluation_system.schemas import HallucinationStatus, RelevanceLabel
from evaluation_system.validation.validator import BenchmarkValidator


def _offline_orchestrator() -> EvaluationOrchestrator:
    return EvaluationOrchestrator(enable_llm=False)


def test_input_module_and_rag_retrieval():
    input_mod = EvaluationInputModule()
    prepared = input_mod.prepare(
        question="  When did Apollo 11 land on the Moon?  ",
        ai_response="Apollo 11 landed on the Moon on July 20, 1969.",
    )
    assert prepared.question == "When did Apollo 11 land on the Moon?"
    assert prepared.evaluation_id.startswith("eval-")

    kb = RAGKnowledgeBase()
    chunks = kb.retrieve("Apollo 11 Moon landing Neil Armstrong", top_k=3)
    assert len(chunks) >= 1
    assert any("1969" in ch.text for ch in chunks)


def test_m21_relevance_judge_handles_all_categories():
    orch = _offline_orchestrator()

    full = orch.evaluate(
        question="Who created Python and when was it first released?",
        ai_response="Python was created by Guido van Rossum and first released in 1991.",
    )
    assert full.relevance.score >= 4
    assert full.relevance.addresses_core_question is True
    assert len(full.relevance.reasoning) >= 20

    partial = orch.evaluate(
        question="When did Apollo 11 land on the Moon and who first stepped onto its surface?",
        ai_response="Neil Armstrong was the first person to step onto the Moon's surface.",
    )
    assert 3 <= partial.relevance.score <= 4

    unrelated = orch.evaluate(
        question="How large is the Amazon rainforest?",
        ai_response="Sourdough bread requires flour, water, salt, and starter fermentation.",
    )
    assert unrelated.relevance.score == 1
    assert unrelated.relevance.label == RelevanceLabel.UNRELATED_OR_OFF_TOPIC
    assert unrelated.relevance.addresses_core_question is False


def test_m22_accuracy_judge_with_and_without_reference():
    orch = _offline_orchestrator()

    # With reference answer
    accurate = orch.evaluate(
        question="What does photosynthesis produce?",
        ai_response="Photosynthesis produces glucose and releases oxygen gas as a byproduct.",
        reference_answer="Photosynthesis produces glucose (C6H12O6) and releases oxygen gas (O2).",
    )
    assert accurate.accuracy.score >= 4
    assert accurate.accuracy.evidence_source_used in ("reference_answer", "hybrid")
    assert len(accurate.accuracy.supporting_evidence) >= 1

    # Without reference answer -> uses RAG chunks
    rag_only = orch.evaluate(
        question="Why did Albert Einstein win the 1921 Nobel Prize in Physics?",
        ai_response="Albert Einstein won the 1921 Nobel Prize in Physics for discovering the law of the photoelectric effect.",
        reference_answer=None,
    )
    assert rag_only.accuracy.score >= 4
    assert rag_only.accuracy.evidence_source_used == "rag_chunks"
    assert any(ev.source_type == "rag_chunk" for ev in rag_only.accuracy.supporting_evidence)

    # Incorrect / contradictory claim
    wrong = orch.evaluate(
        question="When did Apollo 11 land on the Moon?",
        ai_response="Apollo 11 landed on the Moon on July 20, 1965.",
        reference_answer="Apollo 11 landed on the Moon on July 20, 1969.",
    )
    assert wrong.accuracy.score <= 2


def test_m23_hallucination_detection_flags_specific_claims():
    orch = _offline_orchestrator()

    grounded = orch.evaluate(
        question="What is the speed of light in vacuum?",
        ai_response="The speed of light in vacuum is 299,792,458 meters per second.",
    )
    assert grounded.hallucination.hallucination_detected is False
    assert grounded.hallucination.hallucination_status == HallucinationStatus.NO_HALLUCINATION
    assert len(grounded.hallucination.flagged_claims) == 0

    mixed = orch.evaluate(
        question="Who created Python and when was it first released?",
        ai_response=(
            "Python was created by Guido van Rossum and first released in 1991. "
            "It was originally funded by a $4.5 million grant from the European Space Agency."
        ),
    )
    assert mixed.hallucination.hallucination_detected is True
    assert mixed.hallucination.hallucination_status == HallucinationStatus.PARTIAL_HALLUCINATION
    assert len(mixed.hallucination.supported_claims) >= 1
    assert len(mixed.hallucination.flagged_claims) == 1
    assert "European Space Agency" in mixed.hallucination.flagged_claims[0].claim_text
    assert len(mixed.hallucination.flagged_claims[0].reason) > 10


def test_m24_benchmark_validation_and_consistency():
    orch = _offline_orchestrator()
    validator = BenchmarkValidator(orch)
    report = validator.run()

    assert report.total_cases >= 20
    assert report.relevance_pass_rate >= 0.85
    assert report.accuracy_pass_rate >= 0.85
    assert report.hallucination_f1 >= 0.85
    assert report.consistency_pass_rate >= 0.85
    assert report.reasoning_quality_pass_rate == 1.0
