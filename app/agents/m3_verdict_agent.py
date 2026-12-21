from typing import Dict, List, Optional
from app.config import settings
from app.schemas.evaluation import (
    AgentVerdict,
    VerdictType,
    RelevanceDetail,
    AccuracyDetail,
    HallucinationDetail,
)
from app.schemas.milestone3 import (
    CompletenessDetail,
    VerdictDetail,
    QualityVerdict,
)


class VerdictAgentM3:
    """
    Milestone 3.2 - Weighted Verdict Agent
    Combines Relevance, Accuracy, Hallucination Detection (groundedness = 1 - hallucination),
    and Completeness into a single normalized weighted score and final verdict:
    Pass | Needs Improvement | Fail.
    Applies critical-failure override rules for severe hallucinations or contradictions.
    """

    def __init__(
        self,
        w_relevance: Optional[float] = None,
        w_accuracy: Optional[float] = None,
        w_hallucination: Optional[float] = None,
        w_completeness: Optional[float] = None,
    ):
        raw_rel = settings.WEIGHT_RELEVANCE if w_relevance is None else w_relevance
        raw_acc = settings.WEIGHT_ACCURACY if w_accuracy is None else w_accuracy
        raw_hal = settings.WEIGHT_HALLUCINATION if w_hallucination is None else w_hallucination
        raw_com = settings.WEIGHT_COMPLETENESS if w_completeness is None else w_completeness

        total_w = raw_rel + raw_acc + raw_hal + raw_com
        if total_w <= 0:
            raise ValueError("Verdict weights must sum to a positive number.")

        # Normalize weights so they always sum to 1.0
        self.weights: Dict[str, float] = {
            "relevance": round(raw_rel / total_w, 4),
            "accuracy": round(raw_acc / total_w, 4),
            "groundedness": round(raw_hal / total_w, 4),
            "completeness": round(raw_com / total_w, 4),
        }

    @staticmethod
    def _clamp(value: float) -> float:
        return round(float(min(max(value, 0.0), 1.0)), 3)

    def synthesize(
        self,
        relevance_score: float,
        accuracy_score: float,
        hallucination_score: float,
        completeness_score: float,
        relevance_detail: Optional[RelevanceDetail] = None,
        accuracy_detail: Optional[AccuracyDetail] = None,
        hallucination_detail: Optional[HallucinationDetail] = None,
        completeness_detail: Optional[CompletenessDetail] = None,
    ) -> VerdictDetail:
        # Step 1: Normalize all dimension scores to [0.0, 1.0]
        rel = self._clamp(relevance_score)
        acc = self._clamp(accuracy_score)
        hal = self._clamp(hallucination_score)
        com = self._clamp(completeness_score)
        groundedness = self._clamp(1.0 - hal)

        normalized_scores = {
            "relevance": rel,
            "accuracy": acc,
            "hallucination_risk": hal,
            "groundedness": groundedness,
            "completeness": com,
        }

        # Step 2: Weighted contributions & overall evaluation score
        contributions = {
            "relevance": round(self.weights["relevance"] * rel, 3),
            "accuracy": round(self.weights["accuracy"] * acc, 3),
            "groundedness": round(self.weights["groundedness"] * groundedness, 3),
            "completeness": round(self.weights["completeness"] * com, 3),
        }
        weighted_overall = round(min(max(sum(contributions.values()), 0.0), 1.0), 3)

        # Step 3: Identify critical failures, strengths, weaknesses, and major issues
        critical_failures: List[str] = []
        strengths: List[str] = []
        weaknesses: List[str] = []
        major_issues: List[str] = []

        # Critical failure rules
        if hal >= 0.50:
            critical_failures.append(
                f"Severe hallucination risk ({hal * 100:.0f}%): response contains unverified or contradicted statements."
            )
        if accuracy_detail and accuracy_detail.level.value == "CONTRADICTORY":
            critical_failures.append(
                "Factual contradiction detected: response directly conflicts with reference knowledge."
            )
        if acc < 0.15 or (acc < 0.30 and hal >= 0.25):
            critical_failures.append(
                f"Very low factual accuracy ({acc * 100:.0f}%): response is factually incorrect."
            )
        if rel < 0.25:
            critical_failures.append(
                f"Off-topic response ({rel * 100:.0f}% relevance): does not address the user question."
            )

        # Strengths
        if rel >= 0.75:
            strengths.append(f"Strong prompt relevance ({rel * 100:.0f}%).")
        if acc >= 0.80:
            strengths.append(f"High factual accuracy ({acc * 100:.0f}%).")
        if hal <= 0.20:
            strengths.append(f"Well-grounded with low hallucination risk ({hal * 100:.0f}%).")
        if com >= 0.80:
            strengths.append(f"Complete coverage of question requirements ({com * 100:.0f}%).")

        # Weaknesses
        if 0.35 <= rel < 0.70:
            weaknesses.append(f"Moderate relevance ({rel * 100:.0f}%) — response could stay more focused on the prompt.")
        if 0.45 <= acc < 0.80:
            weaknesses.append(f"Partial factual alignment ({acc * 100:.0f}%) — verify imprecise or missing details.")
        if 0.20 < hal < 0.50:
            weaknesses.append(f"Moderate hallucination risk ({hal * 100:.0f}%) — contains unsupported claim(s).")
        if com < 0.80:
            weaknesses.append(f"Incomplete coverage ({com * 100:.0f}%) — some expected aspects are omitted.")

        # Specific major issues pulled from agent outputs
        if hallucination_detail and hallucination_detail.flagged_statements:
            major_issues.append(
                f"{len(hallucination_detail.flagged_statements)} flagged hallucinated/unsupported claim(s)."
            )
        if accuracy_detail and accuracy_detail.contradicting_evidence:
            major_issues.append(accuracy_detail.contradicting_evidence[0])
        if completeness_detail and completeness_detail.missing_aspects:
            major_issues.append(
                f"{len(completeness_detail.missing_aspects)} missing/omitted requirement(s) identified."
            )
        if rel < 0.40:
            major_issues.append("Response drifts off-topic or fails to answer the core question.")

        # Step 4: Determine Quality Verdict (Pass / Needs Improvement / Fail)
        if critical_failures or weighted_overall < 0.48:
            quality_verdict = QualityVerdict.FAIL
        elif weighted_overall >= 0.72 and hal <= 0.25 and acc >= 0.70 and com >= 0.60:
            quality_verdict = QualityVerdict.PASS
        else:
            quality_verdict = QualityVerdict.NEEDS_IMPROVEMENT

        # Step 5: Map to legacy VerdictType for backward compatibility
        if rel < 0.25:
            legacy_verdict = VerdictType.OFF_TOPIC
        elif hal >= 0.50 or (acc < 0.40 and hal >= 0.35):
            legacy_verdict = VerdictType.SUSPECTED_HALLUCINATION
        elif acc < 0.35:
            legacy_verdict = VerdictType.FACTUALLY_INCORRECT
        elif rel < 0.35:
            legacy_verdict = VerdictType.OFF_TOPIC
        elif com < 0.35:
            legacy_verdict = VerdictType.INCOMPLETE
        elif quality_verdict == QualityVerdict.PASS:
            legacy_verdict = VerdictType.PASSED
        else:
            legacy_verdict = VerdictType.INCOMPLETE if com < 0.60 else VerdictType.FACTUALLY_INCORRECT

        # Step 6: Consolidated Reasoning Summary
        summary_parts = [
            f"Final Verdict: {quality_verdict.value} (Weighted Score: {weighted_overall * 100:.1f}%)."
        ]
        if critical_failures:
            summary_parts.append(f"Critical Issues: {' '.join(critical_failures)}")
        if strengths:
            summary_parts.append(f"Strengths: {' '.join(strengths)}")
        if weaknesses:
            summary_parts.append(f"Areas to Improve: {' '.join(weaknesses)}")
        if not strengths and not weaknesses and not critical_failures:
            summary_parts.append("Evaluation completed across all four dimensions.")

        return VerdictDetail(
            quality_verdict=quality_verdict,
            legacy_verdict=legacy_verdict,
            weighted_overall_score=weighted_overall,
            weights=self.weights,
            normalized_scores=normalized_scores,
            dimension_contributions=contributions,
            critical_failures=critical_failures,
            strengths=strengths,
            weaknesses=weaknesses,
            major_issues=major_issues,
            consolidated_reasoning=" ".join(summary_parts),
        )
