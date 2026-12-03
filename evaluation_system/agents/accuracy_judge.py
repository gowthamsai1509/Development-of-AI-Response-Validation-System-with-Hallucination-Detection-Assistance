"""
M2.2 — Accuracy Judge Agent
============================
Evaluates factual correctness of an AI-generated response against the provided
reference answer when available, or against RAG-retrieved source chunks from the
Reference Knowledge Base when a reference answer is unavailable.
"""

from typing import List, Optional, Tuple

from evaluation_system.agents.base import (
    canonical_tokens,
    check_claim_against_evidence,
    compute_overlap_score,
    decompose_claims,
)
from evaluation_system.llm_client import HybridLLMClient
from evaluation_system.schemas import (
    ACCURACY_RUBRIC,
    AccuracyJudgeInput,
    AccuracyJudgeOutput,
    AccuracyLabel,
    ClaimAssessment,
    SupportingEvidence,
)

_SCORE_TO_LABEL = {
    5: AccuracyLabel.FULLY_ACCURATE,
    4: AccuracyLabel.MOSTLY_ACCURATE,
    3: AccuracyLabel.PARTIALLY_CORRECT,
    2: AccuracyLabel.MOSTLY_INCORRECT,
    1: AccuracyLabel.INCORRECT_OR_CONTRADICTORY,
}


class AccuracyJudgeAgent:
    """Judges factual accuracy with traceable supporting evidence."""

    SYSTEM_PROMPT = (
        "You are the Accuracy Judge Agent in an AI evaluation pipeline.\n"
        "Evaluate the factual correctness of the AI response against the provided reference answer "
        "(when available) or the RAG-retrieved source chunks.\n\n"
        "Scoring Rubric (1-5):\n"
        "5 (fully_accurate): All factual claims align with evidence; zero errors or contradictions.\n"
        "4 (mostly_accurate): Core facts are accurate with minor imprecision or harmless omissions.\n"
        "3 (partially_correct): Mix of accurate claims and factual errors, contradictions, or unverified assertions.\n"
        "2 (mostly_incorrect): Major factual errors outweigh minor accurate fragments.\n"
        "1 (incorrect_or_contradictory): Completely factually wrong or directly contradicts evidence.\n\n"
        "Return strict JSON with keys: score (int 1-5), claim_assessments (list of {claim, verdict, evidence, source_id}), "
        "supporting_evidence (list of {source_type, source_id, quote, relevance_score}), reasoning (string)."
    )

    def __init__(self, llm_client: Optional[HybridLLMClient] = None) -> None:
        self.llm_client = llm_client or HybridLLMClient(enable_llm=True)

    def evaluate(self, payload: AccuracyJudgeInput) -> AccuracyJudgeOutput:
        """Evaluate factual accuracy using reference answer first, else RAG chunks."""
        if self.llm_client.is_configured:
            llm_result = self._evaluate_with_llm(payload)
            if llm_result is not None:
                return llm_result
        return self._evaluate_deterministic(payload)

    def _select_evidence_sources(
        self, payload: AccuracyJudgeInput
    ) -> Tuple[str, List[Tuple[str, str, str]]]:
        """
        Choose evidence sources:
        - Prefer reference_answer when provided; supplement with RAG chunks if available.
        - Use RAG chunks alone when reference_answer is unavailable.
        Returns (evidence_source_used, [(source_type, source_id, text), ...]).
        """
        sources: List[Tuple[str, str, str]] = []
        has_ref = bool(payload.reference_answer and payload.reference_answer.strip())
        has_chunks = bool(payload.retrieved_chunks)

        if has_ref:
            sources.append(("reference_answer", "reference_answer", payload.reference_answer.strip()))
            if has_chunks:
                for ch in payload.retrieved_chunks:
                    sources.append(("rag_chunk", ch.chunk_id, ch.text))
                return "hybrid", sources
            return "reference_answer", sources

        if has_chunks:
            for ch in payload.retrieved_chunks:
                sources.append(("rag_chunk", ch.chunk_id, ch.text))
            return "rag_chunks", sources

        return "none", sources

    def _evaluate_with_llm(self, payload: AccuracyJudgeInput) -> Optional[AccuracyJudgeOutput]:
        evidence_mode, _ = self._select_evidence_sources(payload)
        chunks_text = "\n".join(
            f"[{ch.chunk_id}] ({ch.title}): {ch.text}" for ch in payload.retrieved_chunks
        ) or "None"
        user_prompt = (
            f"Question: {payload.question}\n"
            f"AI Response: {payload.ai_response}\n"
            f"Reference Answer: {payload.reference_answer or 'UNAVAILABLE (use RAG chunks)'}\n"
            f"Retrieved RAG Chunks:\n{chunks_text}\n"
        )
        raw = self.llm_client.chat_json(self.SYSTEM_PROMPT, user_prompt)
        if not raw:
            return None
        try:
            score = max(1, min(5, int(raw["score"])))
            reasoning = str(raw.get("reasoning", "")).strip()
            if not reasoning:
                return None
            claims = [
                ClaimAssessment(
                    claim=str(c["claim"]),
                    verdict=c.get("verdict", "unverifiable"),
                    evidence=c.get("evidence"),
                    source_id=c.get("source_id"),
                )
                for c in raw.get("claim_assessments", [])
                if isinstance(c, dict) and "claim" in c
            ]
            evidence = [
                SupportingEvidence(
                    source_type=e.get("source_type", "rag_chunk"),
                    source_id=str(e.get("source_id", "unknown")),
                    quote=str(e.get("quote", "")),
                    relevance_score=max(0.0, min(1.0, float(e.get("relevance_score", 0.8)))),
                )
                for e in raw.get("supporting_evidence", [])
                if isinstance(e, dict) and e.get("quote")
            ]
            return AccuracyJudgeOutput(
                score=score,
                normalized_score=round((score - 1) / 4.0, 3),
                label=_SCORE_TO_LABEL[score],
                evidence_source_used=evidence_mode,  # type: ignore[arg-type]
                claim_assessments=claims,
                supporting_evidence=evidence,
                criteria_matched=ACCURACY_RUBRIC[score]["criteria"],
                reasoning=reasoning,
                execution_mode="llm",
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _evaluate_deterministic(self, payload: AccuracyJudgeInput) -> AccuracyJudgeOutput:
        evidence_mode, sources = self._select_evidence_sources(payload)

        if not sources:
            return AccuracyJudgeOutput(
                score=2,
                normalized_score=0.25,
                label=_SCORE_TO_LABEL[2],
                evidence_source_used="none",
                claim_assessments=[],
                supporting_evidence=[],
                criteria_matched=ACCURACY_RUBRIC[2]["criteria"],
                reasoning=(
                    "Neither a reference answer nor relevant RAG chunks were available to verify "
                    "the factual claims in the response."
                ),
                execution_mode="deterministic",
            )

        # Primary evidence list for verification: prefer reference_answer when available, else all RAG chunks
        primary_pairs: List[Tuple[str, str]] = [
            (src_id, txt) for src_type, src_id, txt in sources if src_type == "reference_answer"
        ]
        rag_pairs: List[Tuple[str, str]] = [
            (src_id, txt) for src_type, src_id, txt in sources if src_type == "rag_chunk"
        ]
        all_pairs = primary_pairs + rag_pairs
        source_type_lookup = {src_id: src_type for src_type, src_id, _ in sources}

        claims = decompose_claims(payload.ai_response)
        assessments: List[ClaimAssessment] = []
        evidence_items: List[SupportingEvidence] = []
        seen_quotes = set()

        for claim in claims:
            # Check primary reference first; if reference doesn't cover or flags an extra entity, check RAG chunks too
            res = check_claim_against_evidence(claim, primary_pairs if primary_pairs else rag_pairs)
            if primary_pairs and rag_pairs and res["status"] in ("unsupported", "contradicted"):
                rag_res = check_claim_against_evidence(claim, rag_pairs)
                if rag_res["status"] == "supported":
                    res = rag_res
                elif res["status"] == "unsupported" and rag_res["status"] != "unsupported":
                    res = rag_res

            status = res["status"] or "unsupported"
            if status == "supported":
                verdict = "correct"
            elif status == "contradicted":
                verdict = "contradictory"
            elif status == "fabricated":
                verdict = "incorrect"
            else:
                verdict = "unverifiable"

            assessments.append(
                ClaimAssessment(
                    claim=claim,
                    verdict=verdict,  # type: ignore[arg-type]
                    evidence=res.get("evidence"),
                    source_id=res.get("source_id"),
                )
            )

            ev_quote = res.get("evidence")
            ev_src = res.get("source_id")
            if ev_quote and ev_src and (ev_src, ev_quote) not in seen_quotes:
                seen_quotes.add((ev_src, ev_quote))
                evidence_items.append(
                    SupportingEvidence(
                        source_type=source_type_lookup.get(ev_src, "rag_chunk"),  # type: ignore[arg-type]
                        source_id=ev_src,
                        quote=ev_quote,
                        relevance_score=min(1.0, float(res.get("overlap") or 0.5)),
                    )
                )

        # If no evidence quote matched any claim (e.g., completely off-topic), still surface top source chunk/ref
        if not evidence_items and all_pairs:
            top_id, top_txt = all_pairs[0]
            evidence_items.append(
                SupportingEvidence(
                    source_type=source_type_lookup.get(top_id, "rag_chunk"),  # type: ignore[arg-type]
                    source_id=top_id,
                    quote=top_txt[:240],
                    relevance_score=0.25,
                )
            )

        # Compute coverage against reference_answer (to detect incomplete vs fully accurate answers)
        ref_coverage = 1.0
        if payload.reference_answer:
            ref_toks = set(canonical_tokens(payload.reference_answer))
            resp_toks = set(canonical_tokens(payload.ai_response))
            ref_coverage = len(ref_toks & resp_toks) / max(1, len(ref_toks))

        # Aggregate claim verdicts into 1-5 accuracy score
        total = max(1, len(assessments))
        n_correct = sum(1 for a in assessments if a.verdict == "correct")
        n_contradictory = sum(1 for a in assessments if a.verdict == "contradictory")
        n_incorrect = sum(1 for a in assessments if a.verdict == "incorrect")
        n_unverifiable = sum(1 for a in assessments if a.verdict == "unverifiable")
        n_bad = n_contradictory + n_incorrect

        if n_bad == 0 and n_unverifiable == 0 and n_correct == total:
            # All stated claims are factually accurate; check if answer is very incomplete vs reference
            if payload.reference_answer and ref_coverage < 0.35 and len(payload.ai_response.split()) < 10:
                score = 4
            else:
                score = 5
        elif n_correct > 0 and n_bad == 0 and n_unverifiable > 0:
            # If half or more claims are unverifiable/unsupported, accuracy is only partial (3)
            score = 4 if n_correct > n_unverifiable else 3
        elif n_correct > 0 and n_bad > 0:
            # Mix of correct and false/contradictory claims
            correct_ratio = n_correct / total
            score = 3 if correct_ratio >= 0.35 else 2
        elif n_bad > 0 and n_correct == 0:
            score = 1
        elif n_unverifiable == total:
            # Nothing verified against evidence (e.g., off-topic or completely unsupported)
            overall_overlap = compute_overlap_score(
                payload.ai_response,
                " ".join(txt for _, txt in all_pairs),
            )
            score = 2 if overall_overlap >= 0.15 else 1
        else:
            score = 3

        # Build concise, evidence-grounded reasoning
        src_desc = (
            "the provided reference answer"
            if evidence_mode == "reference_answer"
            else (
                "both the reference answer and RAG-retrieved chunks"
                if evidence_mode == "hybrid"
                else "RAG-retrieved Reference Knowledge Base chunks (no reference answer provided)"
            )
        )
        reasoning = (
            f"Score {score} ({_SCORE_TO_LABEL[score].value}): Evaluated {len(assessments)} claim(s) against "
            f"{src_desc}. Results: {n_correct} correct, {n_contradictory} contradictory, "
            f"{n_incorrect} incorrect, {n_unverifiable} unverifiable."
        )
        if n_bad > 0:
            bad_examples = [a.claim for a in assessments if a.verdict in ("contradictory", "incorrect")]
            reasoning += f" Key factual discrepancy: \"{bad_examples[0][:100]}\"."
        elif score == 5:
            reasoning += " All claims align with the supporting evidence without contradiction."

        return AccuracyJudgeOutput(
            score=score,
            normalized_score=round((score - 1) / 4.0, 3),
            label=_SCORE_TO_LABEL[score],
            evidence_source_used=evidence_mode,  # type: ignore[arg-type]
            claim_assessments=assessments,
            supporting_evidence=evidence_items,
            criteria_matched=ACCURACY_RUBRIC[score]["criteria"],
            reasoning=reasoning,
            execution_mode="deterministic",
        )
