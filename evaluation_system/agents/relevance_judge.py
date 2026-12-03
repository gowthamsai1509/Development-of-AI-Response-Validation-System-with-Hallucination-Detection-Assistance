"""
M2.1 — Relevance Judge Agent
=============================
Evaluates whether an AI-generated response directly and appropriately addresses
the submitted question using a 1-5 rubric, returning a structured score, label,
off-topic segment flags, and explanatory reasoning.
"""

import re
from typing import List, Optional, Tuple

from evaluation_system.agents.base import (
    canonical_tokens,
    compute_overlap_score,
    extract_numbers,
    extract_proper_entities,
)
from evaluation_system.llm_client import HybridLLMClient
from evaluation_system.rag.knowledge_base import split_sentences
from evaluation_system.schemas import (
    RELEVANCE_RUBRIC,
    RelevanceJudgeInput,
    RelevanceJudgeOutput,
    RelevanceLabel,
)

_SCORE_TO_LABEL = {
    5: RelevanceLabel.FULLY_RELEVANT,
    4: RelevanceLabel.MOSTLY_RELEVANT,
    3: RelevanceLabel.PARTIALLY_RELEVANT,
    2: RelevanceLabel.WEAKLY_RELEVANT,
    1: RelevanceLabel.UNRELATED_OR_OFF_TOPIC,
}

_CAUSAL_MARKERS = {
    "because", "caused", "cause", "due", "reason", "since", "result",
    "results", "leads", "lead", "therefore", "thus", "tilt", "tilted",
    "discovering", "discovery", "for",
}

_REFUSAL_PATTERNS = [
    r"\bi\s+(?:cannot|can't|do not|don't)\s+know\b",
    r"\bas\s+an\s+ai\b",
    r"\bi\s+am\s+unable\s+to\b",
]


class RelevanceJudgeAgent:
    """Judges how directly and completely an AI response addresses the question."""

    SYSTEM_PROMPT = (
        "You are the Relevance Judge Agent in an AI evaluation pipeline.\n"
        "Evaluate ONLY whether the AI response directly, appropriately, and completely "
        "addresses the user's question. Do NOT penalize for factual inaccuracy if the response "
        "directly answers what was asked on-topic; judge relevance independently of truth.\n\n"
        "Scoring Rubric (1-5):\n"
        "5 (fully_relevant): Directly, completely, and appropriately addresses the question.\n"
        "4 (mostly_relevant): Directly addresses the main question with minor omissions or brief tangential detail.\n"
        "3 (partially_relevant): Addresses only part of the question or stays incomplete/tangential.\n"
        "2 (weakly_relevant): Shares surface keywords/topic but fails to answer what was actually asked.\n"
        "1 (unrelated_or_off_topic): Completely unrelated, off-topic, or answers a different question.\n\n"
        "Return strict JSON with keys: score (int 1-5), addresses_core_question (bool), "
        "off_topic_segments (list of strings), reasoning (string)."
    )

    def __init__(self, llm_client: Optional[HybridLLMClient] = None) -> None:
        self.llm_client = llm_client or HybridLLMClient(enable_llm=True)

    def evaluate(self, payload: RelevanceJudgeInput) -> RelevanceJudgeOutput:
        """Evaluate response relevance via hybrid LLM-first with deterministic fallback."""
        if self.llm_client.is_configured:
            llm_result = self._evaluate_with_llm(payload)
            if llm_result is not None:
                return llm_result
        return self._evaluate_deterministic(payload)

    def _evaluate_with_llm(self, payload: RelevanceJudgeInput) -> Optional[RelevanceJudgeOutput]:
        user_prompt = (
            f"Question: {payload.question}\n"
            f"AI Response: {payload.ai_response}\n"
            f"Context Hint: {payload.context_hint or 'None'}\n"
        )
        raw = self.llm_client.chat_json(self.SYSTEM_PROMPT, user_prompt)
        if not raw:
            return None
        try:
            score = max(1, min(5, int(raw["score"])))
            label = _SCORE_TO_LABEL[score]
            reasoning = str(raw.get("reasoning", "")).strip()
            if not reasoning:
                return None
            off_topic = [str(s) for s in raw.get("off_topic_segments", []) if str(s).strip()]
            addresses = bool(raw.get("addresses_core_question", score >= 3))
            return RelevanceJudgeOutput(
                score=score,
                normalized_score=round((score - 1) / 4.0, 3),
                label=label,
                addresses_core_question=addresses,
                off_topic_segments=off_topic,
                criteria_matched=RELEVANCE_RUBRIC[score]["criteria"],
                reasoning=reasoning,
                execution_mode="llm",
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _evaluate_deterministic(self, payload: RelevanceJudgeInput) -> RelevanceJudgeOutput:
        q = payload.question.strip()
        r = payload.ai_response.strip()
        q_lower = q.lower()
        r_lower = r.lower()

        q_tokens = set(canonical_tokens(q))
        r_tokens = set(canonical_tokens(r))
        sentences = split_sentences(r)

        # Check explicit non-answer / refusal
        if any(re.search(pat, r_lower) for pat in _REFUSAL_PATTERNS) and len(r.split()) < 25:
            score = 1
            return self._build_output(
                score=score,
                addresses_core=False,
                off_topic=sentences,
                reasoning=(
                    "The response declines to answer or provides a generic refusal instead of "
                    "addressing the submitted question."
                ),
            )

        # Measure topical overlap between question and response
        shared_tokens = q_tokens & r_tokens
        topic_recall = len(shared_tokens) / max(1, len(q_tokens))
        q_entities = extract_proper_entities(q)
        r_entities = extract_proper_entities(r)
        entity_overlap = (
            len(q_entities & r_entities) / max(1, len(q_entities))
            if q_entities
            else 1.0
        )

        # Sentence-level relevance check to isolate off-topic segments
        off_topic_segments: List[str] = []
        on_topic_count = 0
        for sent in sentences:
            sent_overlap = compute_overlap_score(q, sent)
            sent_toks = set(canonical_tokens(sent))
            # Allow pronoun/anaphora follow-up sentences if overall topic matches and sentence isn't unrelated
            has_core_entity = bool(q_entities & extract_proper_entities(sent))
            if sent_overlap >= 0.14 or has_core_entity or (
                topic_recall >= 0.35 and len(sent_toks & r_tokens) > 0 and self._is_pronoun_continuation(sent)
            ):
                on_topic_count += 1
            else:
                off_topic_segments.append(sent)

        # Check question-intent fulfillment (who, when, where, why, how many, yes/no, multi-part)
        intent_score, intent_notes, sub_parts_missed = self._check_question_intent(q_lower, r, r_lower)

        # Completely off-topic guard (independent of sentence length)
        if topic_recall < 0.12 and entity_overlap == 0.0:
            score = 1
            reasoning = (
                f"Score 1 ({RelevanceLabel.UNRELATED_OR_OFF_TOPIC.value}): The response shares virtually no "
                f"key concepts or entities with the question ('{q[:80]}') and discusses an unrelated subject."
            )
            return self._build_output(score, False, sentences, reasoning)

        # Weakly relevant: shares topic words/subject entity, misses core predicate & intent
        non_entity_q = {t for t in q_tokens if t not in q_entities}
        non_entity_overlap = len(non_entity_q & r_tokens) / max(1, len(non_entity_q))
        if (
            (topic_recall < 0.25 and intent_score < 0.45)
            or (intent_score <= 0.30 and on_topic_count == 0)
            or (q_entities and entity_overlap > 0.0 and non_entity_overlap < 0.18 and intent_score < 0.5)
        ):
            score = 2
            reasoning = (
                f"Score 2 ({RelevanceLabel.WEAKLY_RELEVANT.value}): The response touches on surface keywords "
                f"({', '.join(sorted(shared_tokens)[:5]) or 'none'}) but fails to directly answer the core "
                f"question intent ({intent_notes})."
            )
            return self._build_output(score, False, off_topic_segments, reasoning)

        # Compute composite relevance score
        # Only count sentences as off-topic drift if they don't even connect to response's main answer
        off_topic_ratio = len(off_topic_segments) / max(1, len(sentences))
        raw_quality = 0.42 * min(1.0, topic_recall * 1.6) + 0.43 * intent_score + 0.15 * (1.0 - off_topic_ratio)

        # Penalize if multi-part question missed a sub-part or majority of sentences drift off-topic
        if sub_parts_missed > 0 or off_topic_ratio > 0.55:
            raw_quality = min(raw_quality, 0.64)

        if raw_quality >= 0.78 and off_topic_ratio <= 0.25 and sub_parts_missed == 0:
            score = 5
            addresses = True
        elif raw_quality >= 0.62 and sub_parts_missed == 0:
            score = 4
            addresses = True
        elif raw_quality >= 0.40:
            score = 3
            addresses = sub_parts_missed == 0 and intent_score >= 0.5
        else:
            score = 2
            addresses = False

        # Construct clear, informative reasoning
        matched_str = ", ".join(sorted(shared_tokens)[:6]) or "general topic"
        detail_parts = [
            f"Shared focus terms: [{matched_str}] (question coverage={topic_recall:.0%}).",
            f"Question-intent check: {intent_notes}.",
        ]
        if sub_parts_missed > 0:
            detail_parts.append("Only part of the multi-part question was addressed.")
        if off_topic_segments:
            detail_parts.append(
                f"Detected {len(off_topic_segments)} tangential/off-topic sentence(s): "
                f"\"{off_topic_segments[0][:90]}\"."
            )
        else:
            detail_parts.append("All sentences remain focused on the question.")

        reasoning = f"Score {score} ({_SCORE_TO_LABEL[score].value}): " + " ".join(detail_parts)
        return self._build_output(score, addresses, off_topic_segments, reasoning)

    @staticmethod
    def _is_pronoun_continuation(sentence: str) -> bool:
        return bool(re.match(r"^(it|its|they|their|he|she|his|her|this|that|these|those)\b", sentence.strip().lower()))

    @staticmethod
    def _check_question_intent(q_lower: str, response: str, r_lower: str) -> Tuple[float, str, int]:
        """Check whether the response satisfies the structural form requested by the question."""
        notes: List[str] = []
        checks: List[float] = []
        sub_parts_missed = 0

        # Temporal / year / date question
        if re.search(r"\b(when|what year|what date|how long)\b", q_lower):
            has_time = bool(
                re.search(r"\b\d{3,4}\b|\b(january|february|march|april|may|june|july|august|september|october|november|december|century|months?|years?|days?|seconds?|hours?)\b", r_lower)
            )
            checks.append(1.0 if has_time else 0.15)
            notes.append("provides date/time info" if has_time else "missing requested date/time answer")

        # Quantitative / numerical question
        if re.search(r"\b(how much|how many|how tall|how high|how large|how big|how long|what is the speed|percentage|percent)\b", q_lower):
            if re.search(r"\b(how tall|how high|how large|how big|speed)\b", q_lower):
                # Require measurement/unit or non-calendar number (exclude bare month day/year like March 31, 1889)
                has_measure = bool(
                    re.search(r"\b\d[\d,]*(?:\.\d+)?\s*(?:meters?|m|feet|ft|kilometers?|km|miles?|million|billion|percent|%|m/s|kg|pounds?|seconds?|minutes?|hours?|months?|years?)\b", r_lower)
                ) or bool(re.search(r"\b(?:tall|height|high|area|square|speed)\b", r_lower) and extract_numbers(response))
                has_num = has_measure
            else:
                has_num = bool(extract_numbers(response)) or bool(re.search(r"\b(one|two|three|four|five|ten|hundred|thousand|million|billion|several|months?|years?)\b", r_lower))
            checks.append(1.0 if has_num else 0.2)
            notes.append("includes quantitative value" if has_num else "missing requested quantity/measurement")

        # Causal / explanation question
        if re.search(r"\b(why|what causes|how does|explain)\b", q_lower):
            r_toks = set(re.findall(r"[a-z]+", r_lower))
            has_cause = bool(r_toks & _CAUSAL_MARKERS)
            checks.append(1.0 if has_cause else 0.2)
            notes.append("provides explanatory/causal detail" if has_cause else "lacks causal explanation")

        # Who / person question
        if re.search(r"\bwho\b", q_lower):
            has_person = bool(extract_proper_entities(response))
            checks.append(1.0 if has_person else 0.2)
            notes.append("identifies named subject/person" if has_person else "missing named person/entity")

        # Where / location / countries question
        if re.search(r"\b(where|which countries|what countries|what country)\b", q_lower):
            has_loc = bool(extract_proper_entities(response)) or bool(re.search(r"\b(in|at|on|near|across)\b", r_lower))
            checks.append(1.0 if has_loc else 0.25)
            notes.append("provides location context" if has_loc else "missing location context")

        # Multi-part question check (e.g., "Who ... and when ..." or "... and what ...")
        if re.search(r"\band\s+(who|what|when|where|why|how)\b", q_lower):
            if len(checks) >= 2:
                missed = sum(1 for c in checks if c < 0.5)
                sub_parts_missed += missed
            elif len(response.split()) < 10:
                sub_parts_missed += 1

        # Default yes/no or general factual question
        if not checks:
            word_count = len(response.split())
            checks.append(1.0 if word_count >= 5 else 0.5)
            notes.append("direct declarative answer provided" if word_count >= 5 else "very brief response")

        avg_intent = sum(checks) / len(checks)
        return avg_intent, "; ".join(notes), sub_parts_missed

    @staticmethod
    def _build_output(
        score: int,
        addresses_core: bool,
        off_topic: List[str],
        reasoning: str,
    ) -> RelevanceJudgeOutput:
        return RelevanceJudgeOutput(
            score=score,
            normalized_score=round((score - 1) / 4.0, 3),
            label=_SCORE_TO_LABEL[score],
            addresses_core_question=addresses_core,
            off_topic_segments=off_topic,
            criteria_matched=RELEVANCE_RUBRIC[score]["criteria"],
            reasoning=reasoning,
            execution_mode="deterministic",
        )
