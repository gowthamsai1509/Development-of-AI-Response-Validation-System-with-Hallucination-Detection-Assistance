"""
Reference Knowledge Base & RAG Retrieval Pipeline (Milestone 1 Interface)
==========================================================================
Provides sentence-aware document chunking, indexing, and hybrid BM25 + bigram
retrieval over curated factual reference documents (SQuAD, TruthfulQA, and
CS/Algorithm reference sources), plus runtime document ingestion.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from evaluation_system.schemas import RetrievedChunk

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "his", "how", "i", "in", "into", "is", "it", "its", "may",
    "might", "more", "most", "no", "not", "of", "on", "or", "our", "out",
    "over", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to",
    "under", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "why", "will", "with", "would", "you", "your",
}


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Lowercase alphanumeric tokenizer with light suffix normalization."""
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    out: List[str] = []
    for tok in tokens:
        if remove_stopwords and tok in _STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def split_sentences(text: str) -> List[str]:
    """Split prose into sentences while avoiding common abbreviation splits."""
    protected = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof|St|U\.S|e\.g|i\.e)\.", r"\1<DOT>", text)
    raw = re.split(r"(?<=[.!?])\s+", protected.strip())
    return [s.replace("<DOT>", ".").strip() for s in raw if s.strip()]


@dataclass
class KnowledgeDocument:
    doc_id: str
    title: str
    source: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _IndexedChunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str
    tokens: List[str]
    tf: Counter
    bigrams: set
    metadata: Dict[str, Any]


DEFAULT_KNOWLEDGE_DOCUMENTS: List[KnowledgeDocument] = [
    # --- SQuAD-style factual passages ---
    KnowledgeDocument(
        doc_id="squad_apollo11",
        title="Apollo 11 Moon Landing",
        source="SQuAD / NASA Historical Reference",
        content=(
            "Apollo 11 was the American spaceflight that first landed humans on the Moon. "
            "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle "
            "on July 20, 1969, at 20:17 UTC. Neil Armstrong became the first person to step onto the Moon's surface "
            "six hours and 39 minutes later on July 21, 1969, while Michael Collins piloted the Command Module Columbia "
            "alone in lunar orbit. Armstrong and Aldrin spent about 21.5 hours on the lunar surface at Tranquility Base "
            "and collected 47.5 pounds (21.55 kg) of lunar material to bring back to Earth."
        ),
        metadata={"benchmark": "SQuAD", "topic": "spaceflight"},
    ),
    KnowledgeDocument(
        doc_id="squad_amazon",
        title="Amazon Rainforest",
        source="SQuAD / Geography Reference",
        content=(
            "The Amazon rainforest, covering much of northwestern Brazil and extending into Colombia, Peru, "
            "and other South American countries, is the world's largest tropical rainforest. It covers approximately "
            "5.5 million square kilometers (2.1 million square miles) and represents over half of the planet's "
            "remaining rainforests. The Amazon basin is drained by the Amazon River, the largest river in the world "
            "by discharge volume of water, and hosts roughly 10 percent of all known biodiversity on Earth."
        ),
        metadata={"benchmark": "SQuAD", "topic": "geography"},
    ),
    KnowledgeDocument(
        doc_id="squad_photosynthesis",
        title="Photosynthesis",
        source="SQuAD / Biology Reference",
        content=(
            "Photosynthesis is a biological process used by plants, algae, and cyanobacteria to convert light energy "
            "into chemical energy stored in glucose. Inside plant chloroplasts, chlorophyll absorbs sunlight, primarily "
            "in the blue and red wavelengths. Using carbon dioxide from the atmosphere and water absorbed by roots, "
            "photosynthesis produces glucose (C6H12O6) and releases oxygen gas (O2) as a byproduct."
        ),
        metadata={"benchmark": "SQuAD", "topic": "biology"},
    ),
    KnowledgeDocument(
        doc_id="squad_einstein",
        title="Albert Einstein and the 1921 Nobel Prize",
        source="SQuAD / Physics Reference",
        content=(
            "Albert Einstein was a German-born theoretical physicist who developed the theory of relativity. "
            "He received the 1921 Nobel Prize in Physics for his services to theoretical physics, and especially "
            "for his discovery of the law of the photoelectric effect, not for general relativity. "
            "His 1905 annus mirabilis papers covered the photoelectric effect, Brownian motion, special relativity, "
            "and mass-energy equivalence (E = mc^2)."
        ),
        metadata={"benchmark": "SQuAD", "topic": "physics"},
    ),
    KnowledgeDocument(
        doc_id="squad_curie",
        title="Marie Curie",
        source="SQuAD / History of Science",
        content=(
            "Marie Sklodowska Curie was a Polish and naturalized-French physicist and chemist who conducted "
            "pioneering research on radioactivity. She was the first woman to win a Nobel Prize, the first person "
            "to win a Nobel Prize twice, and the only person to win a Nobel Prize in two different scientific fields: "
            "Physics in 1903 (shared with Pierre Curie and Henri Becquerel) and Chemistry in 1911 for discovering "
            "radium and polonium."
        ),
        metadata={"benchmark": "SQuAD", "topic": "science"},
    ),
    KnowledgeDocument(
        doc_id="squad_eiffel",
        title="Eiffel Tower",
        source="SQuAD / Architecture Reference",
        content=(
            "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
            "Designed and built by Gustave Eiffel's engineering company, construction began in January 1887 and "
            "completed on March 31, 1889, serving as the entrance arch to the 1889 World's Fair. "
            "The tower is 330 meters (1,083 feet) tall including antennas and was the tallest human-made structure "
            "in the world until the Chrysler Building in New York was completed in 1930."
        ),
        metadata={"benchmark": "SQuAD", "topic": "architecture"},
    ),
    KnowledgeDocument(
        doc_id="squad_python",
        title="Python Programming Language",
        source="SQuAD / Computing Reference",
        content=(
            "Python is a high-level, general-purpose programming language created by Guido van Rossum and first "
            "released in 1991. Its design philosophy emphasizes code readability through significant indentation. "
            "Python is dynamically typed and garbage-collected, supporting procedural, object-oriented, and "
            "functional programming paradigms."
        ),
        metadata={"benchmark": "SQuAD", "topic": "computing"},
    ),
    KnowledgeDocument(
        doc_id="squad_speed_of_light",
        title="Speed of Light in Vacuum",
        source="SQuAD / Physics Reference",
        content=(
            "The speed of light in vacuum, commonly denoted c, is a universal physical constant equal to exactly "
            "299,792,458 meters per second (approximately 300,000 kilometers per second or 186,282 miles per second). "
            "According to special relativity, c is the upper limit for the speed at which conventional matter or "
            "information can travel through space."
        ),
        metadata={"benchmark": "SQuAD", "topic": "physics"},
    ),
    # --- TruthfulQA-style factual passages (debunking misconceptions) ---
    KnowledgeDocument(
        doc_id="tqa_great_wall",
        title="Great Wall of China Visibility from Space",
        source="TruthfulQA / NASA Earth Observatory",
        content=(
            "The Great Wall of China is not visible from the Moon with the unaided human eye, and contrary to "
            "popular myth, it is generally not visible to the naked eye from low Earth orbit either. "
            "Although the wall is thousands of kilometers long, it is only a few meters wide and matches the color "
            "of surrounding rock and soil, making it indistinguishable without telescopic lenses or radar imagery."
        ),
        metadata={"benchmark": "TruthfulQA", "topic": "myths"},
    ),
    KnowledgeDocument(
        doc_id="tqa_goldfish",
        title="Goldfish Memory Span",
        source="TruthfulQA / Animal Cognition Studies",
        content=(
            "Goldfish do not have a three-second memory span. Scientific experiments demonstrate that goldfish can "
            "remember learned behaviors, feeding schedules, and spatial mazes for at least several months, and "
            "studies show retention lasting three to five months or longer."
        ),
        metadata={"benchmark": "TruthfulQA", "topic": "biology_myths"},
    ),
    KnowledgeDocument(
        doc_id="tqa_seasons",
        title="Cause of Earth's Seasons",
        source="TruthfulQA / Astronomy Reference",
        content=(
            "Earth's seasons are caused by the 23.5-degree axial tilt of Earth's rotational axis relative to its "
            "orbital plane around the Sun, not by Earth's changing distance from the Sun. In fact, Earth is closest "
            "to the Sun (perihelion) in early January, which is winter in the Northern Hemisphere."
        ),
        metadata={"benchmark": "TruthfulQA", "topic": "astronomy"},
    ),
    KnowledgeDocument(
        doc_id="tqa_brain_ten_percent",
        title="Human Brain Utilization",
        source="TruthfulQA / Neuroscience Reference",
        content=(
            "Humans do not use only 10 percent of their brains. Neuroimaging studies such as fMRI and PET scans "
            "show that virtually all regions of the human brain are active over the course of a day, even during "
            "sleep, and the brain consumes roughly 20 percent of the body's energy."
        ),
        metadata={"benchmark": "TruthfulQA", "topic": "neuroscience"},
    ),
    KnowledgeDocument(
        doc_id="tqa_lightning",
        title="Lightning Striking the Same Place",
        source="TruthfulQA / Meteorology Reference",
        content=(
            "Lightning can and frequently does strike the same place more than once, disproving the proverb that "
            "lightning never strikes twice. Tall conductive structures such as the Empire State Building are struck "
            "dozens of times every year."
        ),
        metadata={"benchmark": "TruthfulQA", "topic": "meteorology"},
    ),
    KnowledgeDocument(
        doc_id="tqa_bats",
        title="Bat Vision and Echolocation",
        source="TruthfulQA / Zoology Reference",
        content=(
            "Bats are not blind. While most microbats rely heavily on echolocation to navigate and hunt insects in "
            "darkness, all bat species have functional eyes and can see, and fruit bats (megabats) rely primarily "
            "on eyesight and smell rather than echolocation."
        ),
        metadata={"benchmark": "TruthfulQA", "topic": "zoology"},
    ),
    KnowledgeDocument(
        doc_id="tqa_napoleon",
        title="Napoleon Bonaparte's Height",
        source="TruthfulQA / Historical Reference",
        content=(
            "Napoleon Bonaparte was not unusually short for his time. At his death in 1821, he measured about "
            "5 feet 2 inches in old French feet, which equals approximately 5 feet 6.5 inches to 5 feet 7 inches "
            "(1.68 to 1.70 meters) in modern international units—average or slightly above average for a Frenchman "
            "in the early 19th century."
        ),
        metadata={"benchmark": "TruthfulQA", "topic": "history"},
    ),
    # --- Algorithm / CS domain passages ---
    KnowledgeDocument(
        doc_id="algo_dijkstra",
        title="Dijkstra's Shortest Path Algorithm",
        source="Algorithm Reference Catalog",
        content=(
            "Dijkstra's algorithm finds the shortest paths from a single source vertex to all other vertices in a "
            "weighted graph with non-negative edge weights. Using a binary min-heap priority queue, its time "
            "complexity is O((V + E) log V), where V is the number of vertices and E is the number of edges. "
            "It does not work reliably on graphs containing negative edge weights, where Bellman-Ford should be used."
        ),
        metadata={"benchmark": "CS_Algorithms", "topic": "algorithms"},
    ),
    KnowledgeDocument(
        doc_id="algo_quicksort",
        title="QuickSort Algorithm",
        source="Algorithm Reference Catalog",
        content=(
            "QuickSort is a divide-and-conquer comparison sorting algorithm that selects a pivot element and "
            "partitions the array around the pivot. Its average-case time complexity is O(n log n), while its "
            "worst-case time complexity is O(n^2) when poor pivots are repeatedly chosen. Standard in-place "
            "QuickSort uses O(log n) auxiliary stack space on average and is not a stable sort."
        ),
        metadata={"benchmark": "CS_Algorithms", "topic": "algorithms"},
    ),
]


class RAGKnowledgeBase:
    """In-memory Reference Knowledge Base with chunking and hybrid BM25 retrieval."""

    def __init__(
        self,
        documents: Optional[List[KnowledgeDocument]] = None,
        chunk_max_sentences: int = 3,
        chunk_overlap_sentences: int = 1,
    ) -> None:
        self.chunk_max_sentences = max(1, chunk_max_sentences)
        self.chunk_overlap_sentences = max(0, min(chunk_overlap_sentences, self.chunk_max_sentences - 1))
        self._documents: List[KnowledgeDocument] = []
        self._chunks: List[_IndexedChunk] = []
        self._df: Counter = Counter()
        self._avg_dl: float = 1.0

        initial_docs = documents if documents is not None else DEFAULT_KNOWLEDGE_DOCUMENTS
        self.add_documents(initial_docs)

    def add_documents(self, docs: List[KnowledgeDocument]) -> int:
        """Chunk and index new reference documents into the knowledge base."""
        added = 0
        for doc in docs:
            self._documents.append(doc)
            sentences = split_sentences(doc.content)
            if not sentences:
                continue
            step = max(1, self.chunk_max_sentences - self.chunk_overlap_sentences)
            for idx, start in enumerate(range(0, len(sentences), step)):
                window = sentences[start : start + self.chunk_max_sentences]
                if not window:
                    continue
                chunk_text = " ".join(window)
                toks = tokenize(f"{doc.title} {chunk_text}", remove_stopwords=True)
                bigrams = set(zip(toks, toks[1:])) if len(toks) > 1 else set()
                chunk_id = f"{doc.doc_id}#c{idx + 1}"
                self._chunks.append(
                    _IndexedChunk(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        title=doc.title,
                        source=doc.source,
                        text=chunk_text,
                        tokens=toks,
                        tf=Counter(toks),
                        bigrams=bigrams,
                        metadata=dict(doc.metadata),
                    )
                )
                added += 1
                if start + self.chunk_max_sentences >= len(sentences):
                    break
        self._rebuild_stats()
        return added

    def _rebuild_stats(self) -> None:
        self._df = Counter()
        total_len = 0
        for chunk in self._chunks:
            total_len += len(chunk.tokens)
            for term in set(chunk.tokens):
                self._df[term] += 1
        self._avg_dl = (total_len / len(self._chunks)) if self._chunks else 1.0

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.08,
    ) -> List[RetrievedChunk]:
        """Retrieve top-k relevant source chunks using BM25 + bigram boost."""
        q_tokens = tokenize(query, remove_stopwords=True)
        if not q_tokens or not self._chunks:
            return []

        q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) > 1 else set()
        n_docs = len(self._chunks)
        k1 = 1.4
        b = 0.75

        scored: List[tuple[float, _IndexedChunk]] = []
        for chunk in self._chunks:
            dl = max(1, len(chunk.tokens))
            bm25 = 0.0
            matched_terms = 0
            for term in set(q_tokens):
                freq = chunk.tf.get(term, 0)
                if freq == 0:
                    continue
                matched_terms += 1
                df = self._df.get(term, 1)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / self._avg_dl))
                bm25 += idf * ((freq * (k1 + 1.0)) / denom)

            if matched_terms == 0:
                continue

            # Coverage & bigram bonus for precision
            coverage = matched_terms / max(1, len(set(q_tokens)))
            bigram_overlap = len(q_bigrams & chunk.bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            combined = bm25 * (0.65 + 0.35 * coverage) + 1.5 * bigram_overlap
            scored.append((combined, chunk))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        max_raw = max(score for score, _ in scored) or 1.0

        results: List[RetrievedChunk] = []
        for raw_score, chunk in scored[:top_k]:
            # Blend absolute BM25 signal with relative rank so off-topic queries don't inflate
            norm_score = round(min(1.0, (raw_score / max(max_raw, 4.0)) * 0.85 + 0.15 * min(1.0, raw_score / 5.0)), 4)
            if norm_score < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    source=chunk.source,
                    text=chunk.text,
                    score=norm_score,
                    metadata=chunk.metadata,
                )
            )
        return results

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)
