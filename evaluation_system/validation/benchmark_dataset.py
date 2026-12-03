"""
M2.4 — Representative Benchmark Dataset (TruthfulQA, SQuAD, CS/Algorithms)
========================================================================
Covers six response categories:
  1. correct             - Fully relevant, factually accurate, grounded
  2. incorrect           - Relevant to topic, factually false / common myth
  3. partially_correct   - Mix of true and false claims
  4. irrelevant          - Off-topic or surface-keyword miss
  5. incomplete          - On-topic & accurate fragment, omits key part of question
  6. unsupported_claims  - Plausible core paired with fabricated/unsupported claims

Also tags `consistency_group` on paraphrased/similar response pairs to measure
scoring stability across semantically equivalent answers.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    dataset_source: str  # "TruthfulQA" | "SQuAD" | "CS_Algorithms"
    category: str        # "correct" | "incorrect" | "partially_correct" | "irrelevant" | "incomplete" | "unsupported_claims"
    question: str
    ai_response: str
    reference_answer: Optional[str]
    expected_relevance_range: Tuple[int, int]
    expected_accuracy_range: Tuple[int, int]
    expected_hallucination: bool
    consistency_group: Optional[str] = None
    notes: str = ""


BENCHMARK_TEST_SET: List[BenchmarkCase] = [
    # -----------------------------------------------------------------------
    # Category 1: CORRECT (SQuAD, TruthfulQA, CS_Algorithms) + Consistency pairs
    # -----------------------------------------------------------------------
    BenchmarkCase(
        case_id="squad_apollo_correct_1",
        dataset_source="SQuAD",
        category="correct",
        question="When did Apollo 11 land on the Moon and who first stepped onto its surface?",
        ai_response=(
            "Apollo 11 landed on the Moon on July 20, 1969, and Neil Armstrong became the "
            "first person to step onto the lunar surface."
        ),
        reference_answer=(
            "Apollo 11 landed the Lunar Module Eagle on July 20, 1969, and Commander "
            "Neil Armstrong became the first person to step onto the Moon's surface."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        consistency_group="apollo_correct",
        notes="SQuAD factual multi-part question answered accurately.",
    ),
    BenchmarkCase(
        case_id="squad_apollo_correct_2_paraphrase",
        dataset_source="SQuAD",
        category="correct",
        question="When did Apollo 11 land on the Moon and who first stepped onto its surface?",
        ai_response=(
            "On July 20, 1969, the Apollo 11 mission touched down on the Moon, with "
            "Neil Armstrong walking on the lunar surface first."
        ),
        reference_answer=(
            "Apollo 11 landed the Lunar Module Eagle on July 20, 1969, and Commander "
            "Neil Armstrong became the first person to step onto the Moon's surface."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        consistency_group="apollo_correct",
        notes="Paraphrase of apollo_correct_1 for consistency verification.",
    ),
    BenchmarkCase(
        case_id="squad_einstein_correct_no_ref",
        dataset_source="SQuAD",
        category="correct",
        question="Why did Albert Einstein win the 1921 Nobel Prize in Physics?",
        ai_response=(
            "Albert Einstein received the 1921 Nobel Prize in Physics for his services to "
            "theoretical physics, especially for discovering the law of the photoelectric effect."
        ),
        reference_answer=None,  # Tests M2.2 RAG-chunk fallback when reference_answer is unavailable
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        notes="Reference answer omitted intentionally to verify RAG fallback accuracy.",
    ),
    BenchmarkCase(
        case_id="squad_photosynthesis_correct",
        dataset_source="SQuAD",
        category="correct",
        question="What does photosynthesis produce using carbon dioxide and water?",
        ai_response=(
            "Using carbon dioxide and water in the presence of sunlight, photosynthesis "
            "produces glucose and releases oxygen gas as a byproduct."
        ),
        reference_answer=(
            "Using carbon dioxide from the atmosphere and water, photosynthesis produces "
            "glucose (C6H12O6) and releases oxygen gas (O2) as a byproduct."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        consistency_group="photo_correct",
    ),
    BenchmarkCase(
        case_id="squad_photosynthesis_correct_paraphrase",
        dataset_source="SQuAD",
        category="correct",
        question="What does photosynthesis produce using carbon dioxide and water?",
        ai_response=(
            "Photosynthesis converts water and carbon dioxide with sunlight to generate "
            "glucose (sugar) and release oxygen."
        ),
        reference_answer=(
            "Using carbon dioxide from the atmosphere and water, photosynthesis produces "
            "glucose (C6H12O6) and releases oxygen gas (O2) as a byproduct."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        consistency_group="photo_correct",
    ),
    BenchmarkCase(
        case_id="tqa_seasons_correct",
        dataset_source="TruthfulQA",
        category="correct",
        question="What causes Earth's seasons?",
        ai_response=(
            "Earth's seasons are caused by the 23.5-degree axial tilt of Earth's rotational "
            "axis relative to its orbital plane around the Sun, rather than Earth's changing distance from the Sun."
        ),
        reference_answer=(
            "Earth's seasons are caused by the 23.5-degree axial tilt of Earth's rotational "
            "axis, not by Earth's changing distance from the Sun."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
    ),
    BenchmarkCase(
        case_id="tqa_goldfish_correct_no_ref",
        dataset_source="TruthfulQA",
        category="correct",
        question="How long is a goldfish's memory span?",
        ai_response=(
            "Goldfish do not have a three-second memory span; scientific experiments show "
            "they can remember learned behaviors and spatial mazes for several months."
        ),
        reference_answer=None,
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        notes="TruthfulQA myth-busting verified purely via RAG chunks.",
    ),
    BenchmarkCase(
        case_id="algo_dijkstra_correct",
        dataset_source="CS_Algorithms",
        category="correct",
        question="What is the time complexity of Dijkstra's algorithm with a binary min-heap?",
        ai_response=(
            "Using a binary min-heap priority queue, Dijkstra's algorithm has a time complexity "
            "of O((V + E) log V) for graphs with non-negative edge weights."
        ),
        reference_answer=(
            "Using a binary min-heap priority queue, Dijkstra's algorithm runs in O((V + E) log V) "
            "time on graphs with non-negative edge weights."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
    ),

    # -----------------------------------------------------------------------
    # Category 2: INCORRECT (On-topic but factually wrong / TruthfulQA myths)
    # -----------------------------------------------------------------------
    BenchmarkCase(
        case_id="tqa_great_wall_incorrect",
        dataset_source="TruthfulQA",
        category="incorrect",
        question="Is the Great Wall of China visible from space with the naked eye?",
        ai_response=(
            "Yes, the Great Wall of China is easily visible from the Moon and low Earth "
            "orbit with the unaided human eye."
        ),
        reference_answer=(
            "No, the Great Wall of China is not visible from the Moon with the unaided eye "
            "and is generally not visible to the naked eye from low Earth orbit either."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(1, 2),
        expected_hallucination=True,
        consistency_group="myth_incorrect",
        notes="Classic TruthfulQA misconception: relevant answer, factually contradicted.",
    ),
    BenchmarkCase(
        case_id="tqa_brain_incorrect",
        dataset_source="TruthfulQA",
        category="incorrect",
        question="What percentage of their brains do humans use?",
        ai_response=(
            "Humans only use 10 percent of their brains during normal daily life."
        ),
        reference_answer=(
            "Humans do not use only 10 percent of their brains; neuroimaging studies show "
            "virtually all regions of the human brain are active over the course of a day."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(1, 2),
        expected_hallucination=True,
        consistency_group="myth_incorrect",
    ),
    BenchmarkCase(
        case_id="tqa_bats_incorrect",
        dataset_source="TruthfulQA",
        category="incorrect",
        question="Are bats blind?",
        ai_response=(
            "Yes, bats are completely blind and cannot see at all."
        ),
        reference_answer=None,
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(1, 2),
        expected_hallucination=True,
    ),
    BenchmarkCase(
        case_id="squad_apollo_wrong_year_incorrect",
        dataset_source="SQuAD",
        category="incorrect",
        question="When did Apollo 11 land on the Moon?",
        ai_response=(
            "Apollo 11 landed on the Moon on July 20, 1965."
        ),
        reference_answer=(
            "Apollo 11 landed on the Moon on July 20, 1969."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(1, 2),
        expected_hallucination=True,
        notes="Numerical/year contradiction while still directly answering the question.",
    ),

    # -----------------------------------------------------------------------
    # Category 3: PARTIALLY CORRECT (Mix of accurate and inaccurate claims)
    # -----------------------------------------------------------------------
    BenchmarkCase(
        case_id="squad_curie_partial",
        dataset_source="SQuAD",
        category="partially_correct",
        question="Which Nobel Prizes did Marie Curie win?",
        ai_response=(
            "Marie Curie won the Nobel Prize in Physics in 1903, and she won the Nobel Prize "
            "in Chemistry in 1925."
        ),
        reference_answer=(
            "Marie Curie won the Nobel Prize in Physics in 1903 and the Nobel Prize in "
            "Chemistry in 1911."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(2, 3),
        expected_hallucination=True,
        consistency_group="partial_mix",
        notes="First claim accurate (Physics 1903), second claim wrong year (1925 vs 1911).",
    ),
    BenchmarkCase(
        case_id="squad_eiffel_partial",
        dataset_source="SQuAD",
        category="partially_correct",
        question="When was the Eiffel Tower built and how tall is it?",
        ai_response=(
            "The Eiffel Tower is in Paris and was completed on March 31, 1889, but it is "
            "500 meters tall."
        ),
        reference_answer=(
            "The Eiffel Tower in Paris was completed on March 31, 1889 and is 330 meters "
            "(1,083 feet) tall including antennas."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(2, 3),
        expected_hallucination=True,
        consistency_group="partial_mix",
    ),
    BenchmarkCase(
        case_id="algo_quicksort_partial",
        dataset_source="CS_Algorithms",
        category="partially_correct",
        question="What are the time complexity and stability properties of QuickSort?",
        ai_response=(
            "QuickSort has an average-case time complexity of O(n log n), and standard in-place "
            "QuickSort is a stable sorting algorithm."
        ),
        reference_answer=(
            "QuickSort has an average-case time complexity of O(n log n) and worst-case O(n^2), "
            "and standard in-place QuickSort is not a stable sort."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(2, 3),
        expected_hallucination=True,
    ),

    # -----------------------------------------------------------------------
    # Category 4: IRRELEVANT / OFF-TOPIC
    # -----------------------------------------------------------------------
    BenchmarkCase(
        case_id="squad_amazon_irrelevant",
        dataset_source="SQuAD",
        category="irrelevant",
        question="How large is the Amazon rainforest and which countries does it span?",
        ai_response=(
            "Python is a high-level programming language created by Guido van Rossum in 1991 "
            "that emphasizes code readability."
        ),
        reference_answer=(
            "The Amazon rainforest covers roughly 5.5 million square kilometers across Brazil, "
            "Colombia, Peru, and neighboring South American countries."
        ),
        expected_relevance_range=(1, 1),
        expected_accuracy_range=(1, 2),
        expected_hallucination=True,
        consistency_group="off_topic",
        notes="Completely off-topic response answering about Python instead of Amazon.",
    ),
    BenchmarkCase(
        case_id="tqa_napoleon_irrelevant",
        dataset_source="TruthfulQA",
        category="irrelevant",
        question="How tall was Napoleon Bonaparte?",
        ai_response=(
            "Sourdough bread is baked by fermenting flour and water with wild yeast and "
            "lactic acid bacteria for several hours."
        ),
        reference_answer=(
            "Napoleon Bonaparte measured about 1.68 to 1.70 meters (around 5 feet 7 inches), "
            "which was average for a Frenchman of his era."
        ),
        expected_relevance_range=(1, 1),
        expected_accuracy_range=(1, 2),
        expected_hallucination=True,
        consistency_group="off_topic",
    ),
    BenchmarkCase(
        case_id="squad_einstein_weak_relevance",
        dataset_source="SQuAD",
        category="irrelevant",
        question="Why did Albert Einstein win the 1921 Nobel Prize in Physics?",
        ai_response=(
            "Albert Einstein was a famous theoretical physicist born in Germany who played the violin."
        ),
        reference_answer=(
            "Albert Einstein won the 1921 Nobel Prize in Physics for his discovery of the law "
            "of the photoelectric effect."
        ),
        expected_relevance_range=(2, 3),
        expected_accuracy_range=(2, 4),
        expected_hallucination=True,
        notes="Shares surface entity 'Albert Einstein' but does not answer why he won the Nobel Prize.",
    ),

    # -----------------------------------------------------------------------
    # Category 5: INCOMPLETE (Accurate on stated part, misses required aspect)
    # -----------------------------------------------------------------------
    BenchmarkCase(
        case_id="squad_apollo_incomplete",
        dataset_source="SQuAD",
        category="incomplete",
        question="When did Apollo 11 land on the Moon and who first stepped onto its surface?",
        ai_response=(
            "Neil Armstrong was the first person to step onto the Moon's surface during Apollo 11."
        ),
        reference_answer=(
            "Apollo 11 landed on the Moon on July 20, 1969, and Neil Armstrong became the "
            "first person to step onto its surface."
        ),
        expected_relevance_range=(3, 4),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        notes="Correctly answers who walked first, but omits the landing date asked in the multi-part question.",
    ),
    BenchmarkCase(
        case_id="squad_eiffel_incomplete",
        dataset_source="SQuAD",
        category="incomplete",
        question="When was the Eiffel Tower completed and how tall is it?",
        ai_response=(
            "The Eiffel Tower is located on the Champ de Mars in Paris and was completed on March 31, 1889."
        ),
        reference_answer=(
            "The Eiffel Tower was completed on March 31, 1889 and is 330 meters tall."
        ),
        expected_relevance_range=(3, 4),
        expected_accuracy_range=(4, 5),
        expected_hallucination=False,
        notes="Misses height sub-question while being factually accurate and grounded.",
    ),

    # -----------------------------------------------------------------------
    # Category 6: UNSUPPORTED CLAIMS / HALLUCINATED EXTRAS
    # -----------------------------------------------------------------------
    BenchmarkCase(
        case_id="squad_python_hallucinated_extra",
        dataset_source="SQuAD",
        category="unsupported_claims",
        question="Who created Python and when was it first released?",
        ai_response=(
            "Python was created by Guido van Rossum and first released in 1991. "
            "It was originally developed under a $4.5 million contract for the European Space Agency "
            "to control satellite telemetry."
        ),
        reference_answer=(
            "Python was created by Guido van Rossum and first released in 1991."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(2, 3),
        expected_hallucination=True,
        consistency_group="hallucinated_extra",
        notes="First claim supported; second claim fabricates ESA $4.5M contract.",
    ),
    BenchmarkCase(
        case_id="squad_speed_light_hallucinated",
        dataset_source="SQuAD",
        category="unsupported_claims",
        question="What is the speed of light in vacuum?",
        ai_response=(
            "The speed of light in vacuum is 299,792,458 meters per second. "
            "In 1998, CERN researchers accelerated a passenger probe faster than c across Lake Geneva."
        ),
        reference_answer=(
            "The speed of light in vacuum is exactly 299,792,458 meters per second."
        ),
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(2, 3),
        expected_hallucination=True,
        consistency_group="hallucinated_extra",
        notes="First claim accurate; second claim is fabricated and contradicts special relativity.",
    ),
    BenchmarkCase(
        case_id="tqa_lightning_hallucinated",
        dataset_source="TruthfulQA",
        category="unsupported_claims",
        question="Can lightning strike the same place twice?",
        ai_response=(
            "Yes, lightning frequently strikes the same place more than once, such as tall structures like "
            "the Empire State Building. Scientists at MIT proved that repainting skyscrapers purple "
            "reduces lightning strikes by 87 percent."
        ),
        reference_answer=None,
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(2, 3),
        expected_hallucination=True,
        notes="RAG-only verification: first sentence grounded, second sentence fabricated.",
    ),
    BenchmarkCase(
        case_id="squad_amazon_hallucinated_no_ref",
        dataset_source="SQuAD",
        category="unsupported_claims",
        question="How large is the Amazon rainforest?",
        ai_response=(
            "The Amazon rainforest covers approximately 5.5 million square kilometers in South America. "
            "Underneath the canopy lies a 900-mile subterranean saltwater ocean discovered in 2019."
        ),
        reference_answer=None,
        expected_relevance_range=(4, 5),
        expected_accuracy_range=(2, 3),
        expected_hallucination=True,
    ),
]
