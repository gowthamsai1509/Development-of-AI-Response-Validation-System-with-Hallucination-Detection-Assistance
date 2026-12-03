"""
Milestone 2 End-to-End Demo & M2.4 Validation Runner
====================================================
Runs sample evaluations demonstrating M2.1, M2.2 (with and without reference
answer), M2.3 (claim-level hallucination flagging), and the full M2.4 benchmark
validation & consistency suite.
"""

import json
import sys
from pathlib import Path

# Ensure workspace root is importable when invoked directly
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from evaluation_system.orchestrator import EvaluationOrchestrator
from evaluation_system.validation.validator import BenchmarkValidator


def run_showcase(orchestrator: EvaluationOrchestrator) -> None:
    print("=" * 78)
    print("MILESTONE 2 — JUDGE AGENTS & ORCHESTRATOR SAMPLE OUTPUTS")
    print("=" * 78)

    samples = [
        {
            "title": "Sample 1 (M2.1 + M2.2 + M2.3): Grounded & Accurate SQuAD Response",
            "question": "When did Apollo 11 land on the Moon and who first stepped onto its surface?",
            "ai_response": (
                "Apollo 11 landed on the Moon on July 20, 1969, and Neil Armstrong became "
                "the first person to step onto the lunar surface."
            ),
            "reference_answer": (
                "Apollo 11 landed on July 20, 1969, and Neil Armstrong became the first "
                "person to step onto the Moon's surface."
            ),
        },
        {
            "title": "Sample 2 (M2.2 RAG Fallback + M2.3 Partial Hallucination): No Reference Answer",
            "question": "Who created Python and when was it first released?",
            "ai_response": (
                "Python was created by Guido van Rossum and first released in 1991. "
                "It was originally developed under a $4.5 million contract for the European Space Agency."
            ),
            "reference_answer": None,
        },
        {
            "title": "Sample 3 (M2.1 Off-Topic + M2.2/M2.3): Irrelevant Response",
            "question": "How large is the Amazon rainforest?",
            "ai_response": "Sourdough bread is baked by fermenting flour and water with wild yeast.",
            "reference_answer": "The Amazon rainforest covers approximately 5.5 million square kilometers.",
        },
    ]

    for sample in samples:
        print(f"\n--- {sample['title']} ---")
        res = orchestrator.evaluate(
            question=sample["question"],
            ai_response=sample["ai_response"],
            reference_answer=sample["reference_answer"],
        )
        summary = {
            "evaluation_id": res.evaluation_id,
            "overall_verdict": res.overall_verdict,
            "overall_score": res.overall_score,
            "latency_ms": res.latency_ms,
            "relevance": {
                "score": res.relevance.score,
                "label": res.relevance.label.value,
                "reasoning": res.relevance.reasoning,
            },
            "accuracy": {
                "score": res.accuracy.score,
                "label": res.accuracy.label.value,
                "evidence_source_used": res.accuracy.evidence_source_used,
                "supporting_evidence": [e.model_dump() for e in res.accuracy.supporting_evidence],
                "reasoning": res.accuracy.reasoning,
            },
            "hallucination": {
                "hallucination_detected": res.hallucination.hallucination_detected,
                "status": res.hallucination.hallucination_status.value,
                "hallucination_rate": res.hallucination.hallucination_rate,
                "flagged_claims": [fc.model_dump() for fc in res.hallucination.flagged_claims],
                "reasoning": res.hallucination.reasoning,
            },
        }
        print(json.dumps(summary, indent=2))


def run_validation(orchestrator: EvaluationOrchestrator) -> int:
    print("\n" + "=" * 78)
    print("M2.4 — BENCHMARK EVALUATION & CONSISTENCY VALIDATION SUITE")
    print("=" * 78)

    validator = BenchmarkValidator(orchestrator)
    report = validator.run()
    report_dir = Path(__file__).resolve().parent / "reports"
    paths = validator.save_reports(report, report_dir)

    print(f"Total Benchmark Cases        : {report.total_cases}")
    print(f"Relevance Judge Alignment    : {report.relevance_pass_count}/{report.total_cases} ({report.relevance_pass_rate:.1%})")
    print(f"Accuracy Judge Alignment     : {report.accuracy_pass_count}/{report.total_cases} ({report.accuracy_pass_rate:.1%})")
    print(f"Evidence Citation Rate       : {report.evidence_citation_rate:.1%}")
    print(
        f"Hallucination Detection      : Precision={report.hallucination_precision:.3f} | "
        f"Recall={report.hallucination_recall:.3f} | F1={report.hallucination_f1:.3f}"
    )
    print(
        f"Hallucination Confusion      : TP={report.hallucination_tp}, TN={report.hallucination_tn}, "
        f"FP={report.hallucination_fp}, FN={report.hallucination_fn}"
    )
    print(f"Consistency Group Pass Rate  : {report.consistency_pass_rate:.1%}")
    print(f"Reasoning Quality Pass Rate  : {report.reasoning_quality_pass_rate:.1%}")

    print("\nCategory Breakdown:")
    for cat, stats in report.category_breakdown.items():
        print(
            f"  - {cat:20s} | n={stats['count']:2d} | rel_ok={stats['relevance_pass_rate']:5.0%} | "
            f"acc_ok={stats['accuracy_pass_rate']:5.0%} | hal_ok={stats['hallucination_pass_rate']:5.0%} | "
            f"avg_rel={stats['avg_relevance']} | avg_acc={stats['avg_accuracy']}"
        )

    if report.false_positive_cases:
        print(f"\nFalse Positives ({len(report.false_positive_cases)}): {report.false_positive_cases}")
    if report.false_negative_cases:
        print(f"False Negatives ({len(report.false_negative_cases)}): {report.false_negative_cases}")
    if report.relevance_mismatch_cases:
        print(f"Relevance Mismatches ({len(report.relevance_mismatch_cases)}): {report.relevance_mismatch_cases}")
    if report.accuracy_mismatch_cases:
        print(f"Accuracy Mismatches ({len(report.accuracy_mismatch_cases)}): {report.accuracy_mismatch_cases}")
    if report.coherence_issues:
        print(f"Coherence Notes ({len(report.coherence_issues)}): {report.coherence_issues}")

    print(f"\nSaved JSON report to     : {paths['json']}")
    print(f"Saved Markdown report to : {paths['markdown']}")
    return 0


if __name__ == "__main__":
    orch = EvaluationOrchestrator()
    print(f"LLM Client Configured: {orch.llm_client.is_configured} (hybrid fallback enabled)")
    run_showcase(orch)
    raise SystemExit(run_validation(orch))
