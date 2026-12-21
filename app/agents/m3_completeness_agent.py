import re
from typing import List, Optional, Tuple
from app.agents.base_agent import BaseJudgeAgent
from app.schemas.evaluation import AgentVerdict
from app.schemas.milestone3 import CompletenessDetail, CompletenessLevel

STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "the", "a", "an", "and", "or", "but", "if", "then",
    "else", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "once", "here",
    "there", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "can", "will", "just", "should", "now", "lot", "you", "your",
    "they", "their", "them", "this", "that", "these", "those", "also", "many",
    "much", "explain", "describe", "list", "give", "tell", "please", "usually",
    "typically", "commonly", "actually", "used", "using", "make", "makes"
}


def _stem(word: str) -> str:
    w = word.lower().strip()
    for suffix in ["ingly", "ation", "ition", "ment", "ness", "able", "ible", "ing", "ies", "ied", "ed", "es", "s"]:
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def _keywords(text: str) -> List[str]:
    words = re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower())
    seen = set()
    result = []
    for w in words:
        if w in STOPWORDS or w.isdigit():
            continue
        st = _stem(w)
        if st not in seen:
            seen.add(st)
            result.append(w)
    return result


class CompletenessJudgeAgentM3(BaseJudgeAgent):
    """
    Milestone 3.1 - Enhanced Completeness Judge Agent
    Assesses whether all aspects and sub-questions of the prompt are addressed.
    Uses Reference Answer (priority 1), Source Document (priority 2),
    or RAG-retrieved Knowledge Base chunks (priority 3) to extract expected requirements.
    """

    def __init__(self):
        super().__init__(name="CompletenessJudgeAgent", dimension="completeness")

    def extract_requirements(
        self,
        question: str,
        reference_answer: Optional[str] = None,
        source_document: Optional[str] = None,
        retrieved_context: Optional[str] = None,
    ) -> Tuple[List[str], str]:
        requirements: List[str] = []

        # 1. Extract sub-questions / clauses from the submitted question
        q_clean = question.strip()
        sub_qs = [p.strip() for p in re.split(r"\?\s*", q_clean) if p.strip()]
        if len(sub_qs) > 1:
            for sq in sub_qs:
                requirements.append(f"Answer sub-question: '{sq}?'")
        else:
            # Split compound prompts like "Explain X and Y" or "What is X and why does it happen?"
            parts = re.split(r"\s+(?:and|as well as|plus)\s+", q_clean.rstrip("?"), maxsplit=2, flags=re.IGNORECASE)
            if len(parts) > 1 and all(len(p.split()) >= 2 for p in parts):
                for p in parts:
                    requirements.append(f"Address prompt aspect: '{p.strip()}'")
            else:
                requirements.append(f"Directly answer: '{q_clean}'")

        # 2. Extract expected information points from best available ground-truth source
        source_used = "Question Only"
        expected_text = ""
        if reference_answer and reference_answer.strip():
            expected_text = reference_answer.strip()
            source_used = "User Reference Answer"
        elif source_document and source_document.strip():
            expected_text = source_document.strip()
            source_used = "User Source Document"
        elif retrieved_context and retrieved_context.strip():
            expected_text = retrieved_context.strip()
            source_used = "RAG Retrieved Benchmark Knowledge"

        if expected_text:
            # Clean metadata prefixes like "[truthfulqa: ...]" or "Question: ..."
            cleaned_lines = []
            for line in expected_text.splitlines():
                line_s = re.sub(r"^\[.*?\]\s*", "", line).strip()
                if line_s.lower().startswith(("question:", "topic:", "verified answer:", "extracted answer:", "alternative factual")):
                    # Keep the answer body after colon for answer lines
                    if any(line_s.lower().startswith(p) for p in ("verified answer:", "extracted answer:", "factual evidence:")):
                        body = line_s.split(":", 1)[1].strip()
                        if body:
                            cleaned_lines.append(body)
                    continue
                if line_s:
                    cleaned_lines.append(line_s)

            source_body = " ".join(cleaned_lines) if cleaned_lines else expected_text
            # Split into discrete informational clauses
            clauses = re.split(r"(?<=[.!?;])\s+", source_body)
            added = 0
            for clause in clauses:
                c = clause.strip()
                if len(c.split()) >= 4 and len(c) <= 220:
                    requirements.append(f"Cover expected fact: '{c}'")
                    added += 1
                if added >= 4:
                    break

            # If clause splitting produced nothing (e.g., short phrase reference), keep the whole phrase
            if added == 0 and len(source_body.split()) >= 1:
                requirements.append(f"Cover expected info: '{source_body[:160]}'")

        return requirements, source_used

    def _extract_requirement_body(self, req: str) -> str:
        match = re.search(r"'(.+)'$", req)
        return match.group(1) if match else req

    def analyze_completeness(
        self,
        question: str,
        ai_response: str,
        reference_answer: Optional[str] = None,
        retrieved_context: Optional[str] = None,
        source_document: Optional[str] = None,
    ) -> CompletenessDetail:
        resp_clean = ai_response.strip()
        resp_words = resp_clean.split()
        flags: List[str] = []

        requirements, source_used = self.extract_requirements(
            question=question,
            reference_answer=reference_answer,
            source_document=source_document,
            retrieved_context=retrieved_context,
        )

        # Severe brevity guard
        if len(resp_words) < 3:
            return CompletenessDetail(
                score=0.10,
                level=CompletenessLevel.SUBSTANTIALLY_INCOMPLETE,
                source_used=source_used,
                identified_requirements=requirements,
                addressed_aspects=[],
                partially_addressed_aspects=[],
                missing_aspects=requirements,
                reasoning="Response is severely truncated or too brief (under 3 words) to address the question requirements.",
                flags=["EXTREME_BREVITY", "SUBSTANTIALLY_INCOMPLETE"],
            )

        resp_stems = {_stem(k) for k in _keywords(resp_clean)}
        resp_lower = resp_clean.lower()

        addressed: List[str] = []
        partial: List[str] = []
        missing: List[str] = []
        req_scores: List[float] = []

        for req in requirements:
            body = self._extract_requirement_body(req)
            req_kws = _keywords(body)
            if not req_kws:
                # Very short phrase check (e.g., "2017" or "silicon")
                tokens = [t.lower() for t in re.findall(r"\b[a-zA-Z0-9]+\b", body) if len(t) >= 2]
                if tokens and any(t in resp_lower for t in tokens):
                    addressed.append(req)
                    req_scores.append(1.0)
                else:
                    missing.append(req)
                    req_scores.append(0.0)
                continue

            req_stems = {_stem(k) for k in req_kws}
            matched = req_stems.intersection(resp_stems)
            coverage = len(matched) / max(len(req_stems), 1)

            # Check numeric tokens explicitly (important for dates/percentages like 2017, 100%)
            req_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", body))
            resp_nums = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", resp_clean))
            if req_nums:
                num_hit = len(req_nums.intersection(resp_nums)) / len(req_nums)
                coverage = 0.70 * coverage + 0.30 * num_hit

            if coverage >= 0.55:
                addressed.append(req)
                req_scores.append(min(1.0, 0.75 + 0.25 * coverage))
            elif coverage >= 0.25:
                partial.append(req)
                req_scores.append(0.45 + 0.30 * coverage)
            else:
                missing.append(req)
                req_scores.append(coverage * 0.60)

        avg_req_coverage = sum(req_scores) / max(len(req_scores), 1)
        sentence_count = len([s for s in re.split(r"[.!?]+", resp_clean) if len(s.strip().split()) >= 3])
        depth_factor = min(1.0, len(resp_words) / max(len(question.split()) * 1.4, 12))
        structure_factor = min(1.0, sentence_count / 1.5)

        raw_score = 0.70 * avg_req_coverage + 0.20 * depth_factor + 0.10 * structure_factor
        # If every requirement is addressed, ensure score reflects COMPLETE
        if not missing and not partial:
            raw_score = max(raw_score, 0.88)
        elif missing and len(missing) == len(requirements):
            raw_score = min(raw_score, 0.35)

        score = round(float(min(max(raw_score, 0.0), 1.0)), 3)

        if score >= 0.80:
            level = CompletenessLevel.COMPLETE
            reasoning = (
                f"Response is COMPLETE ({score * 100:.1f}%). It addresses {len(addressed)}/{len(requirements)} "
                f"identified requirements using {source_used} as the completeness baseline."
            )
        elif score >= 0.45:
            level = CompletenessLevel.PARTIALLY_COMPLETE
            flags.append("PARTIALLY_COMPLETE")
            omission_preview = "; ".join(self._extract_requirement_body(m)[:60] for m in missing[:2])
            if omission_preview:
                reasoning = (
                    f"Response is PARTIALLY COMPLETE ({score * 100:.1f}%). Covered {len(addressed)}/{len(requirements)} "
                    f"requirements ({len(partial)} partial, {len(missing)} missing). Key omissions: {omission_preview}."
                )
            else:
                reasoning = (
                    f"Response is PARTIALLY COMPLETE ({score * 100:.1f}%). Addressed {len(addressed)}/{len(requirements)} "
                    f"requirements; {len(partial)} aspect(s) need fuller explanation."
                )
        else:
            level = CompletenessLevel.SUBSTANTIALLY_INCOMPLETE
            flags.append("SUBSTANTIALLY_INCOMPLETE")
            flags.append("MISSING_KEY_ASPECTS")
            omission_preview = "; ".join(self._extract_requirement_body(m)[:60] for m in missing[:2])
            reasoning = (
                f"Response is SUBSTANTIALLY INCOMPLETE ({score * 100:.1f}%). Only {len(addressed)}/{len(requirements)} "
                f"requirements were covered ({len(missing)} missing). Missing details include: {omission_preview or 'core answer elements'}."
            )

        if len(missing) > 0 and "MISSING_KEY_ASPECTS" not in flags:
            flags.append("MISSING_KEY_ASPECTS")

        return CompletenessDetail(
            score=score,
            level=level,
            source_used=source_used,
            identified_requirements=requirements,
            addressed_aspects=addressed,
            partially_addressed_aspects=partial,
            missing_aspects=missing,
            reasoning=reasoning,
            flags=flags,
        )

    def evaluate(
        self,
        question: str,
        ai_response: str,
        reference_answer: Optional[str] = None,
        retrieved_context: Optional[str] = None,
        source_document: Optional[str] = None,
    ) -> AgentVerdict:
        detail = self.analyze_completeness(
            question=question,
            ai_response=ai_response,
            reference_answer=reference_answer,
            retrieved_context=retrieved_context,
            source_document=source_document,
        )
        return AgentVerdict(
            agent_name=self.name,
            dimension=self.dimension,
            score=detail.score,
            reasoning=detail.reasoning,
            flags=detail.flags,
            metadata={
                "level": detail.level.value,
                "source_used": detail.source_used,
                "addressed_count": len(detail.addressed_aspects),
                "missing_count": len(detail.missing_aspects),
                "missing_aspects": detail.missing_aspects,
            },
        )
