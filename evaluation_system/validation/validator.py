"""
M2.4 — Agent Evaluation & Consistency Validation Runner
=======================================================
Runs the representative TruthfulQA / SQuAD / CS benchmark suite through the
EvaluationOrchestrator and measures:
  - Expected vs actual scoring alignment (Relevance & Accuracy)
  - Hallucination Detection Precision, Recall, F1, False Positives, False Negatives
  - Cross-case scoring consistency on paraphrased / similar-category groups
  - Reasoning quality and evidence-traceability checks
  - Cross-agent coherence checks (e.g., irrelevant vs high accuracy)
"""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation_system.orchestrator import EvaluationOrchestrator
from evaluation_system.validation.benchmark_dataset import BENCHMARK_TEST_SET, BenchmarkCase


@dataclass
class CaseValidationOutcome:
    case_id: str
    dataset_source: str
    category: str
    relevance_score: int
    expected_relevance_range: tuple
    relevance_pass: bool
    accuracy_score: int
    expected_accuracy_range: tuple
    accuracy_pass: bool
    accuracy_evidence_source: str
    accuracy_evidence_count: int
    hallucination_detected: bool
    expected_hallucination: bool
    hallucination_pass: bool
    hallucination_status: str
    flagged_claims_count: int
    flagged_claim_texts: List[str]
    reasoning_quality_pass: bool
    coherence_warnings: List[str]
    relevance_reasoning: str
    accuracy_reasoning: str
    hallucination_reasoning: str


@dataclass
class ConsistencyGroupResult:
    group_name: str
    case_ids: List[str]
    relevance_scores: List[int]
    accuracy_scores: List[int]
    hallucination_flags: List[bool]
    relevance_spread: int
    accuracy_spread: int
    consistent: bool


@dataclass
class ValidationReport:
    total_cases: int
    relevance_pass_count: int
    relevance_pass_rate: float
    accuracy_pass_count: int
    accuracy_pass_rate: float
    evidence_citation_rate: float
    hallucination_tp: int
    hallucination_tn: int
    hallucination_fp: int
    hallucination_fn: int
    hallucination_precision: float
    hallucination_recall: float
    hallucination_f1: float
    false_positive_cases: List[str]
    false_negative_cases: List[str]
    relevance_mismatch_cases: List[str]
    accuracy_mismatch_cases: List[str]
    reasoning_quality_pass_rate: float
    coherence_issues: List[Dict[str, Any]]
    consistency_groups: List[ConsistencyGroupResult]
    consistency_pass_rate: float
    category_breakdown: Dict[str, Dict[str, Any]]
    case_outcomes: List[CaseValidationOutcome] = field(default_factory=list)


class BenchmarkValidator:
    """Executes M2.4 validation and consistency checks across benchmark cases."""

    def __init__(self, orchestrator: Optional[EvaluationOrchestrator] = None) -> None:
        self.orchestrator = orchestrator or EvaluationOrchestrator()

    def run(self, cases: Optional[List[BenchmarkCase]] = None) -> ValidationReport:
        dataset = cases if cases is not None else BENCHMARK_TEST_SET
        outcomes: List[CaseValidationOutcome] = []
        grouped: Dict[str, List[CaseValidationOutcome]] = defaultdict(list)

        tp = tn = fp = fn = 0
        rel_pass_cnt = acc_pass_cnt = ev_cited_cnt = reason_pass_cnt = 0
        fp_cases: List[str] = []
        fn_cases: List[str] = []
        rel_mismatches: List[str] = []
        acc_mismatches: List[str] = []
        coherence_issues: List[Dict[str, Any]] = []
        cat_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "rel_pass": 0, "acc_pass": 0, "hal_pass": 0, "rel_scores": [], "acc_scores": []}
        )

        for case in dataset:
            res = self.orchestrator.evaluate(
                question=case.question,
                ai_response=case.ai_response,
                reference_answer=case.reference_answer,
                evaluation_id=case.case_id,
            )

            rel_ok = case.expected_relevance_range[0] <= res.relevance.score <= case.expected_relevance_range[1]
            acc_ok = case.expected_accuracy_range[0] <= res.accuracy.score <= case.expected_accuracy_range[1]
            hal_ok = res.hallucination.hallucination_detected == case.expected_hallucination

            if rel_ok:
                rel_pass_cnt += 1
            else:
                rel_mismatches.append(
                    f"{case.case_id} (got {res.relevance.score}, expected {case.expected_relevance_range})"
                )

            if acc_ok:
                acc_pass_cnt += 1
            else:
                acc_mismatches.append(
                    f"{case.case_id} (got {res.accuracy.score}, expected {case.expected_accuracy_range})"
                )

            if len(res.accuracy.supporting_evidence) > 0:
                ev_cited_cnt += 1

            # Confusion matrix for hallucination detection
            if case.expected_hallucination and res.hallucination.hallucination_detected:
                tp += 1
            elif not case.expected_hallucination and not res.hallucination.hallucination_detected:
                tn += 1
            elif not case.expected_hallucination and res.hallucination.hallucination_detected:
                fp += 1
                fp_cases.append(case.case_id)
            else:
                fn += 1
                fn_cases.append(case.case_id)

            # Reasoning quality check: non-trivial explanation from all 3 judges
            reason_ok = (
                len(res.relevance.reasoning.strip()) >= 25
                and len(res.accuracy.reasoning.strip()) >= 25
                and len(res.hallucination.reasoning.strip()) >= 25
            )
            if reason_ok:
                reason_pass_cnt += 1

            # Cross-agent coherence checks
            case_coherence: List[str] = list(res.warnings)
            if res.relevance.score == 1 and res.accuracy.score > 2:
                case_coherence.append(
                    f"Irrelevant response (rel={res.relevance.score}) received high accuracy ({res.accuracy.score})."
                )
            if res.hallucination.hallucination_detected and res.accuracy.score == 5:
                case_coherence.append(
                    "Hallucination detected yet Accuracy scored 5/5."
                )
            if case_coherence:
                coherence_issues.append({"case_id": case.case_id, "notes": case_coherence})

            outcome = CaseValidationOutcome(
                case_id=case.case_id,
                dataset_source=case.dataset_source,
                category=case.category,
                relevance_score=res.relevance.score,
                expected_relevance_range=case.expected_relevance_range,
                relevance_pass=rel_ok,
                accuracy_score=res.accuracy.score,
                expected_accuracy_range=case.expected_accuracy_range,
                accuracy_pass=acc_ok,
                accuracy_evidence_source=res.accuracy.evidence_source_used,
                accuracy_evidence_count=len(res.accuracy.supporting_evidence),
                hallucination_detected=res.hallucination.hallucination_detected,
                expected_hallucination=case.expected_hallucination,
                hallucination_pass=hal_ok,
                hallucination_status=res.hallucination.hallucination_status.value,
                flagged_claims_count=len(res.hallucination.flagged_claims),
                flagged_claim_texts=[fc.claim_text for fc in res.hallucination.flagged_claims],
                reasoning_quality_pass=reason_ok,
                coherence_warnings=case_coherence,
                relevance_reasoning=res.relevance.reasoning,
                accuracy_reasoning=res.accuracy.reasoning,
                hallucination_reasoning=res.hallucination.reasoning,
            )
            outcomes.append(outcome)

            if case.consistency_group:
                grouped[case.consistency_group].append(outcome)

            cs = cat_stats[case.category]
            cs["count"] += 1
            cs["rel_pass"] += int(rel_ok)
            cs["acc_pass"] += int(acc_ok)
            cs["hal_pass"] += int(hal_ok)
            cs["rel_scores"].append(res.relevance.score)
            cs["acc_scores"].append(res.accuracy.score)

        n = max(1, len(dataset))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        consistency_results: List[ConsistencyGroupResult] = []
        consistent_groups = 0
        for g_name, items in grouped.items():
            rels = [x.relevance_score for x in items]
            accs = [x.accuracy_score for x in items]
            hals = [x.hallucination_detected for x in items]
            rel_spread = max(rels) - min(rels)
            acc_spread = max(accs) - min(accs)
            is_consistent = rel_spread <= 1 and acc_spread <= 1 and len(set(hals)) == 1
            if is_consistent:
                consistent_groups += 1
            consistency_results.append(
                ConsistencyGroupResult(
                    group_name=g_name,
                    case_ids=[x.case_id for x in items],
                    relevance_scores=rels,
                    accuracy_scores=accs,
                    hallucination_flags=hals,
                    relevance_spread=rel_spread,
                    accuracy_spread=acc_spread,
                    consistent=is_consistent,
                )
            )

        consistency_rate = (
            consistent_groups / len(consistency_results) if consistency_results else 1.0
        )

        # Summarize category breakdown
        breakdown: Dict[str, Dict[str, Any]] = {}
        for cat, stats in cat_stats.items():
            cnt = stats["count"]
            breakdown[cat] = {
                "count": cnt,
                "relevance_pass_rate": round(stats["rel_pass"] / cnt, 3),
                "accuracy_pass_rate": round(stats["acc_pass"] / cnt, 3),
                "hallucination_pass_rate": round(stats["hal_pass"] / cnt, 3),
                "avg_relevance": round(sum(stats["rel_scores"]) / cnt, 2),
                "avg_accuracy": round(sum(stats["acc_scores"]) / cnt, 2),
            }

        return ValidationReport(
            total_cases=len(dataset),
            relevance_pass_count=rel_pass_cnt,
            relevance_pass_rate=round(rel_pass_cnt / n, 3),
            accuracy_pass_count=acc_pass_cnt,
            accuracy_pass_rate=round(acc_pass_cnt / n, 3),
            evidence_citation_rate=round(ev_cited_cnt / n, 3),
            hallucination_tp=tp,
            hallucination_tn=tn,
            hallucination_fp=fp,
            hallucination_fn=fn,
            hallucination_precision=round(precision, 3),
            hallucination_recall=round(recall, 3),
            hallucination_f1=round(f1, 3),
            false_positive_cases=fp_cases,
            false_negative_cases=fn_cases,
            relevance_mismatch_cases=rel_mismatches,
            accuracy_mismatch_cases=acc_mismatches,
            reasoning_quality_pass_rate=round(reason_pass_cnt / n, 3),
            coherence_issues=coherence_issues,
            consistency_groups=consistency_results,
            consistency_pass_rate=round(consistency_rate, 3),
            category_breakdown=breakdown,
            case_outcomes=outcomes,
        )

    @staticmethod
    def save_reports(report: ValidationReport, output_dir: Path) -> Dict[str, Path]:
        """Persist JSON and Markdown validation reports to `output_dir`."""
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "m2_validation_report.json"
        md_path = output_dir / "m2_validation_report.md"

        json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

        lines = [
            "# Milestone 2 — Agent Evaluation & Consistency Validation Report",
            "",
            "## Summary Metrics",
            f"- **Total Benchmark Cases**: {report.total_cases}",
            f"- **Relevance Judge Alignment**: {report.relevance_pass_count}/{report.total_cases} ({report.relevance_pass_rate:.1%})",
            f"- **Accuracy Judge Alignment**: {report.accuracy_pass_count}/{report.total_cases} ({report.accuracy_pass_rate:.1%})",
            f"- **Evidence Citation Rate**: {report.evidence_citation_rate:.1%}",
            f"- **Hallucination Detection**: Precision={report.hallucination_precision:.3f}, Recall={report.hallucination_recall:.3f}, F1={report.hallucination_f1:.3f} (TP={report.hallucination_tp}, TN={report.hallucination_tn}, FP={report.hallucination_fp}, FN={report.hallucination_fn})",
            f"- **Consistency Group Pass Rate**: {report.consistency_pass_rate:.1%}",
            f"- **Reasoning Quality Pass Rate**: {report.reasoning_quality_pass_rate:.1%}",
            "",
            "## Category Breakdown",
            "| Category | Cases | Rel Pass | Acc Pass | Hal Pass | Avg Rel | Avg Acc |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cat, stats in report.category_breakdown.items():
            lines.append(
                f"| {cat} | {stats['count']} | {stats['relevance_pass_rate']:.0%} | "
                f"{stats['accuracy_pass_rate']:.0%} | {stats['hallucination_pass_rate']:.0%} | "
                f"{stats['avg_relevance']} | {stats['avg_accuracy']} |"
            )

        lines.extend([
            "",
            "## Consistency Groups",
            "| Group | Cases | Relevance Scores | Accuracy Scores | Hallucination Flags | Consistent |",
            "|---|---|---|---|---|---|",
        ])
        for cg in report.consistency_groups:
            lines.append(
                f"| {cg.group_name} | {', '.join(cg.case_ids)} | {cg.relevance_scores} | "
                f"{cg.accuracy_scores} | {cg.hallucination_flags} | {'PASS' if cg.consistent else 'FAIL'} |"
            )

        lines.extend([
            "",
            "## Case-by-Case Results",
            "| Case ID | Dataset | Category | Rel (Exp) | Acc (Exp) | Evidence | Hal (Exp) | Flagged Claims |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for o in report.case_outcomes:
            lines.append(
                f"| {o.case_id} | {o.dataset_source} | {o.category} | "
                f"{o.relevance_score} {o.expected_relevance_range} {'OK' if o.relevance_pass else 'MISS'} | "
                f"{o.accuracy_score} {o.expected_accuracy_range} {'OK' if o.accuracy_pass else 'MISS'} | "
                f"{o.accuracy_evidence_source} ({o.accuracy_evidence_count}) | "
                f"{o.hallucination_detected} (exp {o.expected_hallucination}) {'OK' if o.hallucination_pass else 'MISS'} | "
                f"{o.flagged_claims_count} |"
            )

        md_path.write_text("\n".join(lines), encoding="utf-8")
        return {"json": json_path, "markdown": md_path}
