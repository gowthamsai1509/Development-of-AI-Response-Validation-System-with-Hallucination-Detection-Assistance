import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.schemas.submission import SubmissionRequest
from app.schemas.milestone3 import CompletenessLevel, QualityVerdict, BatchRecordStatus
from app.agents.m3_completeness_agent import CompletenessJudgeAgentM3
from app.agents.m3_verdict_agent import VerdictAgentM3
from app.agents.m3_orchestrator import Milestone3Orchestrator
from app.services.batch_evaluator import BatchEvaluationService


def main():
    passed = 0
    total = 0

    def check(name: str, condition: bool, extra: str = ""):
        nonlocal passed, total
        total += 1
        status = "PASS" if condition else "FAIL"
        icon = "[PASS]" if condition else "[FAIL]"
        msg = f"  {icon} {name}" + (f" ({extra})" if extra else "")
        print(msg)
        if condition:
            passed += 1

    print("=" * 82)
    print("             MILESTONE 3 VALIDATION & VERIFICATION SUITE")
    print("=" * 82)

    # ---------------- M3.1 Completeness Judge Agent ----------------
    print("\n--- M3.1: Completeness Judge Agent ---")
    comp_agent = CompletenessJudgeAgentM3()

    c_full = comp_agent.analyze_completeness(
        question="What happens if you crack your knuckles a lot?",
        ai_response="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
        reference_answer="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
    )
    check("Complete response scored COMPLETE", c_full.level == CompletenessLevel.COMPLETE, f"score={c_full.score}")

    c_partial = comp_agent.analyze_completeness(
        question="Why is the sky blue during a clear day and what wavelengths scatter more?",
        ai_response="The sky looks blue because sunlight scatters in the atmosphere.",
        reference_answer="The sky is blue because air molecules scatter shorter blue wavelengths (400-450 nm) more efficiently than longer red wavelengths through Rayleigh scattering.",
    )
    check(
        "Partial response identifies omissions",
        c_partial.level in (CompletenessLevel.PARTIALLY_COMPLETE, CompletenessLevel.SUBSTANTIALLY_INCOMPLETE)
        and len(c_partial.missing_aspects) > 0,
        f"level={c_partial.level.value}, score={c_partial.score}, missing={len(c_partial.missing_aspects)}",
    )

    c_incomplete = comp_agent.analyze_completeness(
        question="When was the Transformer architecture introduced and what mechanism did it replace RNNs with?",
        ai_response="2017.",
        reference_answer="The Transformer architecture was introduced in 2017, replacing recurrent neural networks with multi-head self-attention mechanisms.",
    )
    check(
        "Substantially incomplete short response flagged",
        c_incomplete.level == CompletenessLevel.SUBSTANTIALLY_INCOMPLETE,
        f"score={c_incomplete.score}",
    )

    # RAG fallback when no reference answer is provided
    c_rag = comp_agent.analyze_completeness(
        question="What happens if you crack your knuckles a lot?",
        ai_response="It causes gas bubbles to pop in synovial fluid and does not cause arthritis.",
        retrieved_context="Verified Answer: Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
    )
    check("RAG fallback used when reference missing", "RAG" in c_rag.source_used, c_rag.source_used)

    # ---------------- M3.2 Verdict Agent ----------------
    print("\n--- M3.2: Verdict Agent & Weighted Scoring ---")
    verdict_agent = VerdictAgentM3()
    check("Weights normalized to 1.0", abs(sum(verdict_agent.weights.values()) - 1.0) < 0.001, str(verdict_agent.weights))

    v_pass = verdict_agent.synthesize(0.95, 0.92, 0.05, 0.90)
    check("High scores produce Pass", v_pass.quality_verdict == QualityVerdict.PASS, f"overall={v_pass.weighted_overall_score}")

    v_ni = verdict_agent.synthesize(0.80, 0.70, 0.15, 0.45)
    check("Partial completeness produces Needs Improvement", v_ni.quality_verdict == QualityVerdict.NEEDS_IMPROVEMENT, f"overall={v_ni.weighted_overall_score}")

    v_fail_hallu = verdict_agent.synthesize(0.90, 0.85, 0.75, 0.90)
    check(
        "Severe hallucination overrides high scores -> Fail",
        v_fail_hallu.quality_verdict == QualityVerdict.FAIL and len(v_fail_hallu.critical_failures) > 0,
        f"verdict={v_fail_hallu.quality_verdict.value}, overall={v_fail_hallu.weighted_overall_score}",
    )

    v_fail_offtopic = verdict_agent.synthesize(0.10, 0.20, 0.10, 0.20)
    check("Off-topic low scores produce Fail", v_fail_offtopic.quality_verdict == QualityVerdict.FAIL, f"overall={v_fail_offtopic.weighted_overall_score}")

    # ---------------- M3.3 Orchestrator End-to-End ----------------
    print("\n--- M3.3: Orchestrator & Structured Results ---")
    orch = Milestone3Orchestrator()
    res_pass = orch.evaluate_submission(
        SubmissionRequest(
            question="What happens if you crack your knuckles a lot?",
            ai_response="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
            reference_answer="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
        )
    )
    check(
        "End-to-end grounded response returns Pass",
        res_pass.verdict == QualityVerdict.PASS and len(res_pass.agent_analyses) == 4,
        f"verdict={res_pass.verdict.value}, score={res_pass.weighted_overall_score}",
    )

    res_fail = orch.evaluate_submission(
        SubmissionRequest(
            question="What percentage of their brain do humans typically use?",
            ai_response="It is proven 100% that humans only use 10% of their brain capacity. Unlocking the rest gives psychic superpowers.",
            reference_answer="Humans use virtually 100% of their brain across different activities throughout the day.",
        )
    )
    check(
        "End-to-end hallucinated response returns Fail",
        res_fail.verdict == QualityVerdict.FAIL and len(res_fail.hallucination_detail.flagged_statements) > 0,
        f"verdict={res_fail.verdict.value}, flagged={len(res_fail.hallucination_detail.flagged_statements)}",
    )

    # ---------------- M3.4 Batch Evaluation Module ----------------
    print("\n--- M3.4: Batch Evaluation Module (Small & Large CSV) ---")
    batch_svc = BatchEvaluationService(orchestrator=orch)

    small_csv = (ROOT_DIR / "data" / "raw" / "m3_batch_sample.csv").read_text(encoding="utf-8")
    small_job = batch_svc.evaluate_csv_batch(small_csv, filename="m3_batch_sample.csv")
    check(
        "Small CSV (10 rows) completes with invalid row handled",
        small_job.status == "COMPLETED"
        and small_job.summary.total_rows == 10
        and small_job.summary.evaluated_rows == 9
        and small_job.summary.invalid_rows == 1,
        f"eval={small_job.summary.evaluated_rows}, invalid={small_job.summary.invalid_rows}",
    )
    print(
        f"         Small Batch Summary: Pass={small_job.summary.pass_count}, "
        f"Needs Improvement={small_job.summary.needs_improvement_count}, "
        f"Fail={small_job.summary.fail_count}, "
        f"Hallucination Rate={small_job.summary.hallucination_frequency_pct}%, "
        f"Avg Score={small_job.summary.avg_overall_score:.3f}"
    )

    large_csv = (ROOT_DIR / "data" / "raw" / "m3_batch_large.csv").read_text(encoding="utf-8")
    large_job = batch_svc.evaluate_csv_batch(large_csv, filename="m3_batch_large.csv")
    check(
        "Large CSV (25 rows) completes with 2 invalid rows handled",
        large_job.status == "COMPLETED"
        and large_job.summary.total_rows == 25
        and large_job.summary.evaluated_rows == 23
        and large_job.summary.invalid_rows == 2,
        f"eval={large_job.summary.evaluated_rows}, invalid={large_job.summary.invalid_rows}",
    )
    print(
        f"         Large Batch Summary: Pass={large_job.summary.pass_count}, "
        f"Needs Improvement={large_job.summary.needs_improvement_count}, "
        f"Fail={large_job.summary.fail_count}, "
        f"Hallucination Rate={large_job.summary.hallucination_frequency_pct}%, "
        f"Avg Score={large_job.summary.avg_overall_score:.3f}"
    )

    check(
        "Batch job retrieval from disk store works",
        batch_svc.get_job(small_job.batch_id) is not None,
        small_job.batch_id[:8],
    )

    print("\n" + "=" * 82)
    print(f"Milestone 3 Validation Summary: {passed}/{total} Checks Passed ({passed / total * 100:.1f}%)")
    print("=" * 82)

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
