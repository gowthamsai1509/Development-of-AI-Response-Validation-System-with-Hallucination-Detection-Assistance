# Final Project Report — AI Response Validation System with Hallucination Detection Assistance

## 1. Problem Statement & Objectives

Large Language Models (LLMs) frequently generate fluent, confident responses that are factually inaccurate, incomplete, or completely fabricated (**hallucinations**). Traditional surface-overlap metrics such as BLEU and ROUGE fail to detect factual inversions (e.g., *"causes arthritis"* vs. *"does not cause arthritis"*), while single-prompt LLM judges introduce bias and self-hallucination.

**Objectives:**
1. Ground response validation in an external **RAG Reference Knowledge Base** seeded with TruthfulQA and SQuAD benchmarks.
2. Evaluate responses independently across **Relevance, Accuracy, Hallucination Detection (claim-level), and Completeness**.
3. Synthesize scores into an explainable weighted verdict (**`Pass`**, **`Needs Improvement`**, **`Fail`**).
4. Support single-response evaluation, fault-tolerant **CSV batch evaluation**, a real-time **Evaluation Scoring Dashboard**, and **PDF report export**.
5. Validate the platform end-to-end and compare two distinct AI systems objectively.

---

## 2. System Design & Implementation

The platform uses a layered FastAPI architecture:
- **Frontend (`app/static/m3/`):** Responsive three-tab web dashboard — *Single Evaluation*, *Batch Evaluation (CSV)*, and *Evaluation Dashboard & Reports* — built with HTML5, CSS3, and Vanilla JavaScript (zero external CDN dependency).
- **Backend (`app/m3_app.py`, `app/api/`):** FastAPI REST API with Pydantic v2 validation and automatic Swagger documentation (`/docs`).
- **RAG Pipeline (`app/knowledge_base/`):** Recursive sliding-window chunking (`400` chars, `50` overlap), offline TF-IDF + TruncatedSVD (LSA) dense embeddings, and FAISS `IndexFlatIP` vector store with automatic NumPy fallback.
- **Multi-Agent Committee (`app/agents/`):** Relevance Judge, Accuracy Judge, Claim-Level Hallucination Detection Agent, Completeness Judge, and Weighted Verdict Engine orchestrated by a central Evaluation Orchestrator.
- **Persistence & Reporting (`app/database/`, `app/services/`):** SQLite + SQLAlchemy (`EvaluationRecord`), persisted batch snapshots (`data/processed/m3_batches/`), dynamic analytics aggregator, and ReportLab PDF report generator.

---

## 3. End-to-End Testing & Validation Results

| Validation Suite | Scope | Result |
| :--- | :--- | :--- |
| `scripts/validate_retrieval.py` | Semantic RAG retrieval on benchmark queries | **5 / 5 Passed (100.0%)** |
| `scripts/run_tests.py` | Input validation, chunking, FAISS, judge pipeline | **16 / 16 Passed (100.0%)** |
| `scripts/validate_agent_consistency.py` | 12-case multi-category consistency & confusion matrix | **12 / 12 Verdict Match, 100.0% Hallucination Recall** |
| `scripts/validate_milestone3.py` | Completeness, weighted verdict, small & large CSV batches | **14 / 14 Passed (100.0%)** |
| `scripts/validate_e2e.py` | RAG fallback, consistency, error handling, two AI systems, dashboard math, PDF export, 50-row scalability | **15 / 15 Passed (100.0%)** |

**Scalability Observation:** Evaluating a 50-row batch completed in **`0.25s` (`200.0 rows/s`)**, showing fast local throughput suitable for interactive review and regression batches.

---

## 4. Comparative Demonstration: Two Distinct AI Systems

To demonstrate objective multi-system evaluation, the **same 10 benchmark questions** (covering TruthfulQA misconceptions and SQuAD factual QA) were submitted from two distinct AI response sources:

- **System Alpha (`data/raw/ai_system_alpha_responses.csv`):** A RAG-grounded assistant producing concise, evidence-aligned answers (with one intentionally incomplete answer).
- **System Beta (`data/raw/ai_system_beta_responses.csv`):** An unconstrained baseline LLM mixing accurate answers with popular myths, negation flips, fabricated satellite claims, a one-word reply, and an off-topic response.

| Metric | System Alpha (RAG Grounded) | System Beta (Baseline LLM) |
| :--- | :---: | :---: |
| **Total Evaluated** | `10` | `10` |
| **Pass** | **`9` (90.0%)** | `2` (20.0%) |
| **Needs Improvement** | `1` (10.0%) | `1` (10.0%) |
| **Fail** | **`0` (0.0%)** | **`7` (70.0%)** |
| **Hallucination Rate** | **`0.0%`** | **`80.0%`** |
| **Average Weighted Overall Score** | **`89.1%` (`0.891`)** | **`45.0%` (`0.450`)** |
| **Exported PDF Report** | `docs/reports/system_alpha_report.pdf` (`11,408` bytes) | `docs/reports/system_beta_report.pdf` (`14,012` bytes) |

**Key Takeaway:** The validation platform clearly differentiates a grounded assistant (**89.1% average, 0% hallucinations**) from a hallucination-prone baseline (**45.0% average, 80% hallucination rate**), isolating specific fabricated statements, factual contradictions, and omitted details for review.

A combined PDF summary across all 169 stored evaluation records was also generated at `docs/reports/combined_dashboard_report.pdf` (`117,962` bytes).

---

## 5. Limitations & Future Scope

- **Current Limitations:**
  - The local reference knowledge base uses a curated TruthfulQA/SQuAD subset for fast, offline reproducibility.
  - TF-IDF + SVD embeddings are deterministic and fast but less semantically nuanced than large transformer embedding models for distant paraphrases.
  - Contradiction detection combines lexical/semantic heuristics rather than an external NLI cross-encoder.
- **Future Scope:**
  - Plug-in support for transformer embeddings (`all-MiniLM-L6-v2` or OpenAI embeddings) and optional LLM-as-a-Judge API backends.
  - Custom user document/dataset upload to extend the knowledge base dynamically.
  - Cross-encoder NLI verification for subtle negation and paraphrase contradictions.
  - Scheduled regression testing and CI/CD integration for monitoring AI system updates over time.
