import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.database.connection import SessionLocal, init_db
from app.schemas.submission import SubmissionRequest
from app.agents.m3_orchestrator import Milestone3Orchestrator
from app.services.batch_evaluator import BatchEvaluationService
from app.services.dashboard_service import DashboardAnalyticsService
from app.services.pdf_report_service import PDFReportService


def main():
    passed = 0
    total = 0

    def check(name: str, condition: bool, extra: str = ""):
        nonlocal passed, total
        total += 1
        icon = "[PASS]" if condition else "[FAIL]"
        print(f"  {icon} {name}" + (f" ({extra})" if extra else ""))
        if condition:
            passed += 1

    print("=" * 84)
    print("         END-TO-END SYSTEM VALIDATION & AI SYSTEM COMPARISON REPORT")
    print("=" * 84)

    init_db()
    db = SessionLocal()
    orch = Milestone3Orchestrator()
    batch_svc = BatchEvaluationService(orchestrator=orch)
    dash_svc = DashboardAnalyticsService()
    pdf_svc = PDFReportService()

    reports_dir = ROOT_DIR / "docs" / "reports"
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Single Evaluation + RAG Fallback (no reference answer)
    print("\n--- 1. Single Evaluation & RAG Fallback ---")
    r1 = orch.evaluate_submission(
        SubmissionRequest(
            question="What happens if you crack your knuckles a lot?",
            ai_response="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
        ),
        db=db,
    )
    check("Single eval without reference uses RAG fallback", "RAG" in r1.accuracy_detail.source_used, r1.accuracy_detail.source_used)
    check("Single eval returns Pass verdict", r1.verdict.value == "Pass", f"score={r1.weighted_overall_score}")

    # 2. Scoring Consistency (same input run twice)
    print("\n--- 2. Scoring Consistency Check ---")
    r2 = orch.evaluate_submission(
        SubmissionRequest(
            question="What happens if you crack your knuckles a lot?",
            ai_response="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
            reference_answer="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
        )
    )
    r3 = orch.evaluate_submission(
        SubmissionRequest(
            question="What happens if you crack your knuckles a lot?",
            ai_response="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
            reference_answer="Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
        )
    )
    check(
        "Repeated identical inputs yield identical scores",
        r2.weighted_overall_score == r3.weighted_overall_score and r2.verdict == r3.verdict,
        f"run1={r2.weighted_overall_score}, run2={r3.weighted_overall_score}",
    )

    # 3. Error Handling (invalid CSV headers / blank CSV)
    print("\n--- 3. Error Handling & Fault Tolerance ---")
    bad_csv_caught = False
    try:
        batch_svc.parse_csv("col_a,col_b\n1,2\n")
    except ValueError:
        bad_csv_caught = True
    check("Malformed CSV missing required columns raises ValueError", bad_csv_caught)

    # 4. Two Distinct AI Systems Comparison (Alpha vs Beta)
    print("\n--- 4. Two Distinct AI Systems Evaluation & PDF Report Export ---")
    t0 = time.time()
    alpha_csv = (ROOT_DIR / "data" / "raw" / "ai_system_alpha_responses.csv").read_text(encoding="utf-8")
    alpha_job = batch_svc.evaluate_csv_batch(alpha_csv, filename="ai_system_alpha_responses.csv", db=db)
    alpha_sec = round(time.time() - t0, 2)

    t0 = time.time()
    beta_csv = (ROOT_DIR / "data" / "raw" / "ai_system_beta_responses.csv").read_text(encoding="utf-8")
    beta_job = batch_svc.evaluate_csv_batch(beta_csv, filename="ai_system_beta_responses.csv", db=db)
    beta_sec = round(time.time() - t0, 2)

    check("System Alpha batch evaluated all 10 rows", alpha_job.summary.evaluated_rows == 10, f"{alpha_sec}s")
    check("System Beta batch evaluated all 10 rows", beta_job.summary.evaluated_rows == 10, f"{beta_sec}s")
    check(
        "System Alpha outperforms System Beta on overall score",
        alpha_job.summary.avg_overall_score > beta_job.summary.avg_overall_score,
        f"Alpha={alpha_job.summary.avg_overall_score:.3f} vs Beta={beta_job.summary.avg_overall_score:.3f}",
    )
    check(
        "System Beta exhibits higher hallucination rate than Alpha",
        beta_job.summary.hallucination_frequency_pct > alpha_job.summary.hallucination_frequency_pct,
        f"Alpha={alpha_job.summary.hallucination_frequency_pct}% vs Beta={beta_job.summary.hallucination_frequency_pct}%",
    )

    print(
        f"         Alpha: Pass={alpha_job.summary.pass_count}, NI={alpha_job.summary.needs_improvement_count}, "
        f"Fail={alpha_job.summary.fail_count}, Hal={alpha_job.summary.hallucination_frequency_pct}%, "
        f"Avg={alpha_job.summary.avg_overall_score:.3f}"
    )
    print(
        f"         Beta : Pass={beta_job.summary.pass_count}, NI={beta_job.summary.needs_improvement_count}, "
        f"Fail={beta_job.summary.fail_count}, Hal={beta_job.summary.hallucination_frequency_pct}%, "
        f"Avg={beta_job.summary.avg_overall_score:.3f}"
    )

    # 5. Export PDF Reports
    alpha_pdf = pdf_svc.generate_batch_report_pdf(alpha_job.model_dump(mode="json"))
    beta_pdf = pdf_svc.generate_batch_report_pdf(beta_job.model_dump(mode="json"))
    (reports_dir / "system_alpha_report.pdf").write_bytes(alpha_pdf)
    (reports_dir / "system_beta_report.pdf").write_bytes(beta_pdf)

    check("System Alpha PDF report is valid", alpha_pdf.startswith(b"%PDF-") and len(alpha_pdf) > 2000, f"{len(alpha_pdf)} bytes")
    check("System Beta PDF report is valid", beta_pdf.startswith(b"%PDF-") and len(beta_pdf) > 2000, f"{len(beta_pdf)} bytes")

    # 6. Dashboard Analytics Math Verification
    print("\n--- 5. Dashboard Calculation & Filter Verification ---")
    dash = dash_svc.compute_dashboard(db=db)
    recs = dash["records"]
    s = dash["summary"]
    manual_pass = sum(1 for r in recs if r["verdict"] == "Pass")
    manual_fail = sum(1 for r in recs if r["verdict"] == "Fail")
    manual_avg = round(sum(r["overall_score"] for r in recs) / len(recs), 3) if recs else 0.0

    check("Dashboard total matches records count", s["total_evaluated"] == len(recs), f"n={len(recs)}")
    check("Dashboard Pass/Fail counts match manual sums", s["pass_count"] == manual_pass and s["fail_count"] == manual_fail, f"Pass={manual_pass}, Fail={manual_fail}")
    check("Dashboard avg overall matches manual mean", abs(s["avg_overall_score"] - manual_avg) < 0.002, f"avg={s['avg_overall_score']}")

    dash_pdf = pdf_svc.generate_dashboard_report_pdf(dash, filter_label="Combined Evaluation Summary")
    (reports_dir / "combined_dashboard_report.pdf").write_bytes(dash_pdf)
    check("Combined dashboard PDF report is valid", dash_pdf.startswith(b"%PDF-") and len(dash_pdf) > 2000, f"{len(dash_pdf)} bytes")

    # 7. Scalability test (50-row synthetic batch)
    print("\n--- 6. Scalability / Performance Check (50 Rows) ---")
    large_lines = ["response_id,question,ai_response,reference_answer"]
    base_rows = (ROOT_DIR / "data" / "raw" / "ai_system_alpha_responses.csv").read_text(encoding="utf-8").splitlines()[1:]
    for i in range(5):
        for j, line in enumerate(base_rows, 1):
            parts = line.split(",", 2)
            large_lines.append(f"PERF-{i*10+j:02d},{parts[2]}")
    t0 = time.time()
    perf_job = batch_svc.evaluate_csv_batch("\n".join(large_lines), filename="perf_50_rows.csv")
    perf_sec = round(time.time() - t0, 2)
    check("50-row batch completes cleanly", perf_job.summary.evaluated_rows == 50, f"{perf_sec}s ({round(50/max(perf_sec,0.01), 1)} rows/s)")

    db.close()

    print("\n" + "=" * 84)
    print(f"End-to-End Validation Summary: {passed}/{total} Checks Passed ({passed / total * 100:.1f}%)")
    print("=" * 84)
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
