"""
M2.3 — Hallucination Detection Agent
=====================================
Identifies unsupported, fabricated, or contradicted claims in an AI-generated
response by decomposing the response into atomic claims and cross-referencing
each claim against RAG-retrieved source chunks from the Reference Knowledge Base.
Flags specific hallucinated statements with per-claim explanations.
"""

from typing import List, Optional, Tuple

from evaluation_system.agents.base import (
    check_claim_against_evidence,
    decompose_claims,
)
from evaluation_system.llm_client import HybridLLMClient
from evaluation_system.schemas import (
    ClaimStatus,
    FlaggedClaim,
    HallucinationJudgeInput,
    HallucinationJudgeOutput,
    HallucinationStatus,
)


class HallucinationDetectionAgent:
    """Detects and localizes unsupported, fabricated, or contradicted claims."""

    SYSTEM_PROMPT = (
        "You are the Hallucination Detection Agent in an AI evaluation pipeline.\n"
        "Break the AI response into atomic factual claims and cross-reference EVERY claim "
        "against the RAG-retrieved source chunks.\n"
        "Flag ONLY specific claims that are unsupported, fabricated, or contradicted by the retrieved chunks.\n\n"
        "Return strict JSON with keys:\n"
        "- hallucination_detected (bool)\n"
        "- hallucination_status ('no_hallucination' | 'partial_hallucination' | 'severe_hallucination' | 'insufficient_evidence')\n"
        "- supported_claims (list of strings)\n"
        "- flagged_claims (list of {claim_id, claim_text, status ('unsupported'|'contradicted'|'fabricated'), "
        "reason, supporting_or_contradicting_evidence, source_chunk_id, confidence})\n"
        "- reasoning (string)"
    )

    def __init__(self, llm_client: Optional[HybridLLMClient] = None) -> None:
        self.llm_client = llm_client or HybridLLMClient(enable_llm=True)

    def evaluate(self, payload: HallucinationJudgeInput) -> HallucinationJudgeOutput:
        """Detect claim-level hallucinations against RAG-retrieved source chunks."""
        if self.llm_client.is_configured:
            llm_result = self._evaluate_with_llm(payload)
            if llm_result is not None:
                return llm_result
        return self._evaluate_deterministic(payload)

    def _evaluate_with_llm(self, payload: HallucinationJudgeInput) -> Optional[HallucinationJudgeOutput]:
        chunks_text = "\n".join(
            f"[{ch.chunk_id}] ({ch.title}): {ch.text}" for ch in payload.retrieved_chunks
        ) or "None"
        user_prompt = (
            f"Question: {payload.question}\n"
            f"AI Response: {payload.ai_response}\n"
            f"RAG-Retrieved Source Chunks:\n{chunks_text}\n"
        )
        raw = self.llm_client.chat_json(self.SYSTEM_PROMPT, user_prompt)
        if not raw:
            return None
        try:
            supported = [str(c) for c in raw.get("supported_claims", [])]
            flagged: List[FlaggedClaim] = []
            for idx, item in enumerate(raw.get("flagged_claims", []), start=1):
                if not isinstance(item, dict) or not item.get("claim_text"):
                    continue
                status_str = str(item.get("status", "unsupported")).lower()
                if status_str not in {s.value for s in ClaimStatus}:
                    status_str = ClaimStatus.UNSUPPORTED.value
                flagged.append(
                    FlaggedClaim(
                        claim_id=int(item.get("claim_id", idx)),
                        claim_text=str(item["claim_text"]),
                        status=ClaimStatus(status_str),
                        reason=str(item.get("reason", "Not supported by retrieved source chunks.")),
                        supporting_or_contradicting_evidence=item.get("supporting_or_contradicting_evidence"),
                        source_chunk_id=item.get("source_chunk_id"),
                        confidence=max(0.0, min(1.0, float(item.get("confidence", 0.85)))),
                    )
                )

            total = len(supported) + len(flagged)
            rate = round(len(flagged) / total, 3) if total > 0 else 0.0
            status_val = str(raw.get("hallucination_status", "")).lower()
            if status_val not in {s.value for s in HallucinationStatus}:
                status_val = (
                    HallucinationStatus.NO_HALLUCINATION.value
                    if not flagged
                    else (
                        HallucinationStatus.SEVERE_HALLUCINATION.value
                        if rate >= 0.7
                        else HallucinationStatus.PARTIAL_HALLUCINATION.value
                    )
                )
            reasoning = str(raw.get("reasoning", "")).strip()
            if not reasoning:
                return None
            return HallucinationJudgeOutput(
                hallucination_detected=bool(raw.get("hallucination_detected", bool(flagged))),
                hallucination_status=HallucinationStatus(status_val),
                hallucination_rate=rate,
                total_claims=total,
                supported_claims=supported,
                flagged_claims=flagged,
                evidence_chunks_used=[ch.chunk_id for ch in payload.retrieved_chunks],
                reasoning=reasoning,
                execution_mode="llm",
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _evaluate_deterministic(self, payload: HallucinationJudgeInput) -> HallucinationJudgeOutput:
        chunks = payload.retrieved_chunks
        claims = decompose_claims(payload.ai_response)

        if not chunks:
            # Fallback to reference_answer only if RAG retrieved nothing; otherwise mark insufficient evidence
            if payload.reference_answer:
                evidence_pairs: List[Tuple[str, str]] = [("reference_answer", payload.reference_answer)]
                chunk_ids_used = ["reference_answer"]
            else:
                return HallucinationJudgeOutput(
                    hallucination_detected=False,
                    hallucination_status=HallucinationStatus.INSUFFICIENT_EVIDENCE,
                    hallucination_rate=0.0,
                    total_claims=len(claims),
                    supported_claims=[],
                    flagged_claims=[],
                    evidence_chunks_used=[],
                    reasoning=(
                        "No relevant RAG source chunks were retrieved from the Reference Knowledge Base; "
                        "cannot verify claims as supported or hallucinated."
                    ),
                    execution_mode="deterministic",
                )
        else:
            evidence_pairs = [(ch.chunk_id, ch.text) for ch in chunks]
            chunk_ids_used = [ch.chunk_id for ch in chunks]

        supported_claims: List[str] = []
        flagged_claims: List[FlaggedClaim] = []

        for idx, claim in enumerate(claims, start=1):
            result = check_claim_against_evidence(claim, evidence_pairs)
            status_str = result["status"] or "unsupported"

            if status_str == "supported":
                supported_claims.append(claim)
                continue

            if status_str == "contradicted":
                claim_status = ClaimStatus.CONTRADICTED
                conf = 0.92
            elif status_str == "fabricated":
                claim_status = ClaimStatus.FABRICATED
                conf = 0.88
            else:
                claim_status = ClaimStatus.UNSUPPORTED
                conf = 0.80

            flagged_claims.append(
                FlaggedClaim(
                    claim_id=idx,
                    claim_text=claim,
                    status=claim_status,
                    reason=result["reason"] or "Claim could not be verified against RAG source chunks.",
                    supporting_or_contradicting_evidence=result.get("evidence"),
                    source_chunk_id=result.get("source_id"),
                    confidence=conf,
                )
            )

        total_claims = len(claims)
        n_flagged = len(flagged_claims)
        hallucination_rate = round(n_flagged / total_claims, 3) if total_claims > 0 else 0.0
        hallucination_detected = n_flagged > 0

        if not hallucination_detected:
            status = HallucinationStatus.NO_HALLUCINATION
            reasoning = (
                f"All {total_claims} extracted claim(s) are grounded in and supported by the "
                f"RAG-retrieved source chunks ({', '.join(chunk_ids_used[:3])})."
            )
        else:
            status = (
                HallucinationStatus.SEVERE_HALLUCINATION
                if hallucination_rate >= 0.70
                else HallucinationStatus.PARTIAL_HALLUCINATION
            )
            flagged_summary = "; ".join(
                f"[{fc.status.value}] \"{fc.claim_text[:75]}\"" for fc in flagged_claims[:3]
            )
            reasoning = (
                f"Detected {n_flagged} hallucinated/unsupported statement(s) out of {total_claims} "
                f"claim(s) (rate={hallucination_rate:.0%}). Flagged: {flagged_summary}."
            )

        return HallucinationJudgeOutput(
            hallucination_detected=hallucination_detected,
            hallucination_status=status,
            hallucination_rate=hallucination_rate,
            total_claims=total_claims,
            supported_claims=supported_claims,
            flagged_claims=flagged_claims,
            evidence_chunks_used=chunk_ids_used,
            reasoning=reasoning,
            execution_mode="deterministic",
        )
