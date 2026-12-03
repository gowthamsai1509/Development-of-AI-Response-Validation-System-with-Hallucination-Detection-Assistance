"""
Shared NLP & Claim Verification Utilities for Judge Agents
===========================================================
Provides deterministic claim decomposition, polarity/negation detection,
numerical & temporal mismatch checking, and lexical/semantic grounding helpers.
"""

import re
from typing import Dict, List, Optional, Set, Tuple

from evaluation_system.rag.knowledge_base import split_sentences, tokenize

NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "neither", "nor", "none", "nothing", "nowhere",
    "cannot", "can't", "don't", "doesn't", "didn't", "isn't", "aren't",
    "wasn't", "weren't", "won't", "wouldn't", "couldn't", "shouldn't",
    "disprove", "disproves", "disproving", "false", "myth", "incorrect",
    "unable", "impossible", "fail", "fails", "failed", "without",
}

ANTONYM_PAIRS: List[Tuple[Set[str], Set[str]]] = [
    ({"visible", "seen", "see"}, {"invisible", "indistinguishable", "blind"}),
    ({"blind"}, {"see", "sight", "eyesight", "functional"}),
    ({"closest", "nearest", "perihelion"}, {"farthest", "furthest", "aphelion"}),
    ({"short", "tiny", "small"}, {"tall", "average", "large", "largest"}),
    ({"stable"}, {"unstable"}),
    ({"solid"}, {"liquid"}),
    ({"true", "correct", "accurate"}, {"false", "incorrect", "wrong", "myth"}),
    ({"supports", "works", "compatible"}, {"fails", "incompatible"}),
]

# Light synonym / equivalence expansion for consistent paraphrased scoring
SYNONYM_MAP: Dict[str, str] = {
    "lunar": "moon",
    "astronaut": "person",
    "stepped": "step",
    "walked": "step",
    "touched": "land",
    "earth": "planet",
    "world": "planet",
    "sunlight": "light",
    "sun": "solar",
    "produce": "generate",
    "produces": "generate",
    "release": "produce",
    "releases": "produce",
    "sugar": "glucose",
    "created": "develop",
    "invented": "develop",
    "designed": "build",
    "built": "build",
    "tallest": "high",
    "height": "tall",
    "memory": "remember",
    "recall": "remember",
    "retention": "remember",
    "retain": "remember",
    "several": "multiple",
    "approx": "approximately",
    "roughly": "approximately",
    "around": "approximately",
    "about": "approximately",
    "axial": "axis",
    "tilted": "tilt",
    "unmanned": "automated",
    "only": "exclusively",
    "10%": "10",
    "percent": "pct",
    "percentage": "pct",
    "sorting": "sort",
    "sorted": "sort",
}


def canonical_tokens(text: str) -> List[str]:
    """Tokenize and map common synonyms/equivalents to canonical forms."""
    raw = tokenize(text, remove_stopwords=True)
    return [SYNONYM_MAP.get(tok, tok) for tok in raw]


def extract_numbers(text: str) -> List[str]:
    """Extract normalized numbers (commas removed, e.g., '299,792,458' -> '299792458')."""
    matches = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text)
    return [m.replace(",", "") for m in matches]


def extract_proper_entities(text: str) -> Set[str]:
    """Extract capitalized multi-word or single-word entity names (excluding sentence starts)."""
    entities: Set[str] = set()
    # Multi-word capitalized phrases
    for m in re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text):
        entities.add(m.lower())
    # Single capitalized words that are not purely sentence-initial filler
    sentences = split_sentences(text)
    for sent in sentences:
        words = re.findall(r"\b[A-Za-z][A-Za-z0-9'-]*\b", sent)
        for idx, w in enumerate(words):
            if w[0].isupper() and (idx > 0 or w.lower() not in {"the", "a", "an", "in", "on", "it", "this", "that", "however", "actually", "yes", "no"}):
                entities.add(w.lower())
    return entities


def decompose_claims(text: str) -> List[str]:
    """
    Break an AI response into individual factual claims.
    Splits sentences and further separates independent clauses joined by
    ';' or ', and ' / ' and ' when the right-hand side contains a verb/predicate.
    """
    sentences = split_sentences(text)
    claims: List[str] = []
    for sent in sentences:
        # Split on semicolons first
        parts = [p.strip() for p in re.split(r"\s*;\s*", sent) if p.strip()]
        for part in parts:
            # Split compound sentences joined by ', and ' / ', while ' / ', but ' / ' whereas '
            subparts = re.split(r",\s+(?:and|but|while|whereas)\s+|\s+(?:However|Additionally|Furthermore|Moreover),?\s+", part)
            if len(subparts) == 1:
                claims.append(part)
            else:
                for sp in subparts:
                    sp_clean = sp.strip(" ,.")
                    if len(sp_clean.split()) >= 4:
                        claims.append(sp_clean)
                    elif claims:
                        claims[-1] = f"{claims[-1]}, {sp_clean}"
                    else:
                        claims.append(sp_clean)
    return [c for c in claims if c]


def has_negation(text: str) -> bool:
    lower = text.lower()
    # Double-negation / myth-debunking phrasing (e.g. "disproving ... never") has positive polarity
    if re.search(r"\b(?:disprove|disproves|disproving|debunk|debunks|debunking)\b.*\b(?:never|not|no)\b", lower):
        return False
    if re.search(r"\b(?:rather than|instead of)\b", lower):
        return True
    tokens = set(re.findall(r"[a-z']+", lower))
    return bool(tokens & NEGATION_WORDS)


def check_antonym_conflict(claim: str, reference: str) -> Optional[str]:
    c_toks = set(re.findall(r"[a-z]+", claim.lower()))
    r_toks = set(re.findall(r"[a-z]+", reference.lower()))
    c_neg = has_negation(claim)
    r_neg = has_negation(reference)
    for left, right in ANTONYM_PAIRS:
        # Both positive (or both negative) using opposite antonyms
        if c_neg == r_neg:
            if (c_toks & left) and (r_toks & right) and not (c_toks & right):
                return f"Antonym conflict between {sorted(c_toks & left)} and {sorted(r_toks & right)}"
            if (c_toks & right) and (r_toks & left) and not (c_toks & left):
                return f"Antonym conflict between {sorted(c_toks & right)} and {sorted(r_toks & left)}"
    return None


def _clause_level_polarity_conflict(claim: str, ref_sentence: str) -> Optional[str]:
    """
    Detect direct polarity contradictions between sub-clauses of `claim` and
    sub-clauses of `ref_sentence` (e.g., 'bats are completely blind' vs 'Bats are not blind',
    or 'QuickSort is a stable sorting algorithm' vs 'is not a stable sort').
    """
    split_pat = r"\b(?:and|but|while)\b|,|(?=\b(?:rather than|instead of)\b)"
    claim_clauses = [c.strip() for c in re.split(split_pat, claim, flags=re.IGNORECASE) if c.strip()]
    ref_clauses = [c.strip() for c in re.split(split_pat, ref_sentence, flags=re.IGNORECASE) if c.strip()]

    # Only flag if the best-matching pair of clauses has strong overlap (>= 0.5 of claim clause)
    for c_cl in claim_clauses:
        c_toks = set(canonical_tokens(c_cl))
        if not c_toks:
            continue
        c_neg = has_negation(c_cl)
        best_r_cl: Optional[str] = None
        best_score = 0.0
        best_shared: Set[str] = set()
        for r_cl in ref_clauses:
            r_toks = set(canonical_tokens(r_cl))
            if not r_toks:
                continue
            shared = c_toks & r_toks
            cov = len(shared) / max(1, min(len(c_toks), len(r_toks)))
            if cov > best_score:
                best_score = cov
                best_r_cl = r_cl
                best_shared = shared
        if best_r_cl and len(best_shared) >= 2 and best_score >= 0.50:
            r_neg = has_negation(best_r_cl)
            if c_neg != r_neg:
                return (
                    f"Polarity conflict on {sorted(best_shared)}: claim clause \"{c_cl}\" "
                    f"contradicts reference clause \"{best_r_cl}\"."
                )
    return None


def compute_overlap_score(text_a: str, text_b: str) -> float:
    """Symmetric + recall-weighted overlap between canonical tokens."""
    a_set = set(canonical_tokens(text_a))
    b_set = set(canonical_tokens(text_b))
    if not a_set or not b_set:
        return 0.0
    inter = len(a_set & b_set)
    recall_a = inter / len(a_set)
    jaccard = inter / len(a_set | b_set)
    return round(0.7 * recall_a + 0.3 * jaccard, 4)


def best_matching_sentence(claim: str, reference_texts: List[Tuple[str, str]]) -> Tuple[float, Optional[str], Optional[str]]:
    """
    Find the single sentence across reference_texts [(source_id, text), ...]
    with the highest canonical overlap to `claim`.
    Returns (score, best_sentence, source_id).
    """
    best_score = 0.0
    best_sent: Optional[str] = None
    best_src: Optional[str] = None
    c_toks = set(canonical_tokens(claim))
    if not c_toks:
        return 0.0, None, None

    for src_id, text in reference_texts:
        for sent in split_sentences(text):
            s_toks = set(canonical_tokens(sent))
            if not s_toks:
                continue
            inter = len(c_toks & s_toks)
            if inter == 0:
                continue
            claim_cov = inter / len(c_toks)
            sent_cov = inter / len(s_toks)
            score = 0.72 * claim_cov + 0.28 * sent_cov
            if score > best_score:
                best_score = score
                best_sent = sent
                best_src = src_id
    return round(best_score, 4), best_sent, best_src


def check_claim_against_evidence(
    claim: str,
    evidence_sources: List[Tuple[str, str]],
) -> Dict[str, Optional[str]]:
    """
    Compare a single claim against reference sentences and detect:
      - 'supported' / 'correct'
      - 'contradicted' / 'contradictory' (polarity flip, antonym flip, numeric mismatch, entity mismatch)
      - 'unsupported' (low overlap / novel fabricated specifics)
    """
    overlap, best_sent, best_src = best_matching_sentence(claim, evidence_sources)
    if not best_sent or overlap < 0.20:
        return {
            "status": "unsupported",
            "reason": "No retrieved reference passage supports this claim (insufficient topical or factual overlap).",
            "evidence": best_sent,
            "source_id": best_src,
            "overlap": str(overlap),
        }

    # Check 1: Explicit clause-level negation polarity mismatch against best matching sentence
    conflict_msg = _clause_level_polarity_conflict(claim, best_sent)
    if conflict_msg:
        return {
            "status": "contradicted",
            "reason": conflict_msg,
            "evidence": best_sent,
            "source_id": best_src,
            "overlap": str(overlap),
        }

    # Check 2: Antonym conflict
    antonym_msg = check_antonym_conflict(claim, best_sent)
    if antonym_msg:
        return {
            "status": "contradicted",
            "reason": f"{antonym_msg} relative to reference evidence.",
            "evidence": best_sent,
            "source_id": best_src,
            "overlap": str(overlap),
        }

    # Check 3: Numeric / year mismatch on shared context
    claim_nums = set(extract_numbers(claim))
    sent_nums = set(extract_numbers(best_sent))
    if claim_nums:
        # Check across all sentences of that source before flagging a number mismatch
        all_source_text = " ".join(txt for sid, txt in evidence_sources if sid == best_src)
        all_source_nums = set(extract_numbers(all_source_text))
        unmatched_nums = claim_nums - all_source_nums
        if unmatched_nums:
            # Distinguish direct contradiction (reference has competing numbers) vs fabricated specific
            if sent_nums or all_source_nums:
                return {
                    "status": "contradicted",
                    "reason": (
                        f"Numerical/date value(s) {sorted(unmatched_nums)} conflict with reference "
                        f"value(s) {sorted(sent_nums or all_source_nums)}."
                    ),
                    "evidence": best_sent,
                    "source_id": best_src,
                    "overlap": str(overlap),
                }
            return {
                "status": "fabricated",
                "reason": (
                    f"Specific numerical value(s) {sorted(unmatched_nums)} do not appear in "
                    f"the retrieved reference evidence."
                ),
                "evidence": best_sent,
                "source_id": best_src,
                "overlap": str(overlap),
            }

    # Check 4: Named-entity conflict (e.g., wrong person/city/language named on same topic)
    claim_ents = extract_proper_entities(claim)
    all_ev_text = " ".join(txt for _, txt in evidence_sources)
    ev_ents = extract_proper_entities(all_ev_text)
    harmless = {"earth", "moon", "sun", "utc", "o2", "c6h12o6", "fmri", "pet", "nasa"}
    novel_ents = {
        e for e in claim_ents
        if e not in harmless
        and not any(e in ev or ev in e for ev in ev_ents)
    }
    if novel_ents and overlap < 0.65:
        return {
            "status": "contradicted" if overlap >= 0.35 else "unsupported",
            "reason": (
                f"Introduces entity/name {sorted(novel_ents)} not present in the supporting "
                f"reference text."
            ),
            "evidence": best_sent,
            "source_id": best_src,
            "overlap": str(overlap),
        }

    # Check 5: Unverified novel action/attribute details on an otherwise matching subject
    # (e.g., "Albert Einstein ... played the violin" when reference doesn't mention violin/play)
    all_ev_tokens = set(canonical_tokens(all_ev_text))
    c_tokens = set(canonical_tokens(claim))
    novel_content_tokens = c_tokens - all_ev_tokens
    if len(novel_content_tokens) >= 2 and (len(novel_content_tokens) / max(1, len(c_tokens))) > 0.38 and overlap < 0.65:
        return {
            "status": "unsupported",
            "reason": (
                f"Introduces unverified details {sorted(novel_content_tokens)[:5]} not supported by "
                f"retrieved reference evidence."
            ),
            "evidence": best_sent,
            "source_id": best_src,
            "overlap": str(overlap),
        }

    # Supported threshold
    if overlap >= 0.34:
        return {
            "status": "supported",
            "reason": "Claim is grounded in and consistent with the reference evidence.",
            "evidence": best_sent,
            "source_id": best_src,
            "overlap": str(overlap),
        }

    return {
        "status": "unsupported",
        "reason": "Claim has only weak partial overlap and lacks clear verification in retrieved evidence.",
        "evidence": best_sent,
        "source_id": best_src,
        "overlap": str(overlap),
    }
