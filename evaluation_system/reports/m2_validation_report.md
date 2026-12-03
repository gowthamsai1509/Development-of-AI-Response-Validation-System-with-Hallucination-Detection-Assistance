# Milestone 2 — Agent Evaluation & Consistency Validation Report

## Summary Metrics
- **Total Benchmark Cases**: 24
- **Relevance Judge Alignment**: 24/24 (100.0%)
- **Accuracy Judge Alignment**: 24/24 (100.0%)
- **Evidence Citation Rate**: 100.0%
- **Hallucination Detection**: Precision=1.000, Recall=1.000, F1=1.000 (TP=14, TN=10, FP=0, FN=0)
- **Consistency Group Pass Rate**: 100.0%
- **Reasoning Quality Pass Rate**: 100.0%

## Category Breakdown
| Category | Cases | Rel Pass | Acc Pass | Hal Pass | Avg Rel | Avg Acc |
|---|---:|---:|---:|---:|---:|---:|
| correct | 8 | 100% | 100% | 100% | 5.0 | 5.0 |
| incorrect | 4 | 100% | 100% | 100% | 5.0 | 1.0 |
| partially_correct | 3 | 100% | 100% | 100% | 5.0 | 3.0 |
| irrelevant | 3 | 100% | 100% | 100% | 1.33 | 1.33 |
| incomplete | 2 | 100% | 100% | 100% | 3.0 | 5.0 |
| unsupported_claims | 4 | 100% | 100% | 100% | 4.5 | 3.0 |

## Consistency Groups
| Group | Cases | Relevance Scores | Accuracy Scores | Hallucination Flags | Consistent |
|---|---|---|---|---|---|
| apollo_correct | squad_apollo_correct_1, squad_apollo_correct_2_paraphrase | [5, 5] | [5, 5] | [False, False] | PASS |
| photo_correct | squad_photosynthesis_correct, squad_photosynthesis_correct_paraphrase | [5, 5] | [5, 5] | [False, False] | PASS |
| myth_incorrect | tqa_great_wall_incorrect, tqa_brain_incorrect | [5, 5] | [1, 1] | [True, True] | PASS |
| partial_mix | squad_curie_partial, squad_eiffel_partial | [5, 5] | [3, 3] | [True, True] | PASS |
| off_topic | squad_amazon_irrelevant, tqa_napoleon_irrelevant | [1, 1] | [1, 1] | [True, True] | PASS |
| hallucinated_extra | squad_python_hallucinated_extra, squad_speed_light_hallucinated | [5, 4] | [3, 3] | [True, True] | PASS |

## Case-by-Case Results
| Case ID | Dataset | Category | Rel (Exp) | Acc (Exp) | Evidence | Hal (Exp) | Flagged Claims |
|---|---|---|---|---|---|---|---|
| squad_apollo_correct_1 | SQuAD | correct | 5 (4, 5) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| squad_apollo_correct_2_paraphrase | SQuAD | correct | 5 (4, 5) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| squad_einstein_correct_no_ref | SQuAD | correct | 5 (4, 5) OK | 5 (4, 5) OK | rag_chunks (1) | False (exp False) OK | 0 |
| squad_photosynthesis_correct | SQuAD | correct | 5 (4, 5) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| squad_photosynthesis_correct_paraphrase | SQuAD | correct | 5 (4, 5) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| tqa_seasons_correct | TruthfulQA | correct | 5 (4, 5) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| tqa_goldfish_correct_no_ref | TruthfulQA | correct | 5 (4, 5) OK | 5 (4, 5) OK | rag_chunks (2) | False (exp False) OK | 0 |
| algo_dijkstra_correct | CS_Algorithms | correct | 5 (4, 5) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| tqa_great_wall_incorrect | TruthfulQA | incorrect | 5 (4, 5) OK | 1 (1, 2) OK | hybrid (1) | True (exp True) OK | 1 |
| tqa_brain_incorrect | TruthfulQA | incorrect | 5 (4, 5) OK | 1 (1, 2) OK | hybrid (1) | True (exp True) OK | 1 |
| tqa_bats_incorrect | TruthfulQA | incorrect | 5 (4, 5) OK | 1 (1, 2) OK | rag_chunks (1) | True (exp True) OK | 1 |
| squad_apollo_wrong_year_incorrect | SQuAD | incorrect | 5 (4, 5) OK | 1 (1, 2) OK | hybrid (1) | True (exp True) OK | 1 |
| squad_curie_partial | SQuAD | partially_correct | 5 (4, 5) OK | 3 (2, 3) OK | hybrid (1) | True (exp True) OK | 1 |
| squad_eiffel_partial | SQuAD | partially_correct | 5 (4, 5) OK | 3 (2, 3) OK | hybrid (1) | True (exp True) OK | 1 |
| algo_quicksort_partial | CS_Algorithms | partially_correct | 5 (4, 5) OK | 3 (2, 3) OK | hybrid (1) | True (exp True) OK | 1 |
| squad_amazon_irrelevant | SQuAD | irrelevant | 1 (1, 1) OK | 1 (1, 2) OK | hybrid (1) | True (exp True) OK | 1 |
| tqa_napoleon_irrelevant | TruthfulQA | irrelevant | 1 (1, 1) OK | 1 (1, 2) OK | hybrid (1) | True (exp True) OK | 1 |
| squad_einstein_weak_relevance | SQuAD | irrelevant | 2 (2, 3) OK | 2 (2, 4) OK | hybrid (1) | True (exp True) OK | 1 |
| squad_apollo_incomplete | SQuAD | incomplete | 3 (3, 4) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| squad_eiffel_incomplete | SQuAD | incomplete | 3 (3, 4) OK | 5 (4, 5) OK | hybrid (1) | False (exp False) OK | 0 |
| squad_python_hallucinated_extra | SQuAD | unsupported_claims | 5 (4, 5) OK | 3 (2, 3) OK | hybrid (1) | True (exp True) OK | 1 |
| squad_speed_light_hallucinated | SQuAD | unsupported_claims | 4 (4, 5) OK | 3 (2, 3) OK | hybrid (1) | True (exp True) OK | 1 |
| tqa_lightning_hallucinated | TruthfulQA | unsupported_claims | 5 (4, 5) OK | 3 (2, 3) OK | rag_chunks (1) | True (exp True) OK | 1 |
| squad_amazon_hallucinated_no_ref | SQuAD | unsupported_claims | 4 (4, 5) OK | 3 (2, 3) OK | rag_chunks (1) | True (exp True) OK | 1 |