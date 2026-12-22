# Technical Documentation — AI Response Validation System with Hallucination Detection Assistance

## 1. System Architecture Overview

The platform is a modular, RAG-grounded multi-agent evaluation system designed to validate AI-generated responses for relevance, factual accuracy, hallucination risk, and completeness.

```mermaid
flowchart LR
    UI["Web Dashboard (Single, Batch, Analytics)"] --> API["FastAPI Backend Layer"]
    API --> Input["Input Validation (Pydantic v2)"]
    Input --> Orch["Evaluation Orchestrator"]
    Orch --> RAG["RAG Retrieval Pipeline (FAISS + TF-IDF/SVD)"]
    RAG --> KB["Reference Knowledge Base (TruthfulQA + SQuAD)"]
    Orch --> J1["Relevance Judge"]
    Orch --> J2["Accuracy Judge"]
    Orch --> J3["Hallucination Detection Judge"]
    Orch --> J4["Completeness Judge"]
    J1 & J2 & J3 & J4 --> Verdict["Weighted Verdict Engine"]
    Verdict --> DB["SQLite + Batch JSON Store"]
    DB --> Dash["Evaluation Scoring Dashboard"]
    DB --> PDF["Structured PDF Report Generator (ReportLab)"]
```

---

## 2. Core Modules & Responsibilities

| Module | File | Responsibility |
| :--- | :--- | :--- |
| **Application Entry** | `app/m3_app.py` | Serves FastAPI app, web dashboard, OpenAPI docs, and all REST routers. |
| **Configuration** | `app/config.py` | Central paths, RAG hyperparameters, and scoring weights. |
| **Database Layer** | `app/database/connection.py`, `models.py` | SQLite ORM (`EvaluationRecord`) storing submissions, scores, evidence, and feedback. |
| **Reference Knowledge Base** | `app/knowledge_base/` | Dataset ingestion, sliding-window chunking (`400` chars, `50` overlap), TF-IDF + SVD dense embeddings, FAISS `IndexFlatIP` vector store (with NumPy fallback), and top-K semantic retrieval. |
| **Relevance Judge** | `app/agents/relevance_agent.py` | Scores topical alignment (`FULLY_RELEVANT`, `PARTIALLY_RELEVANT`, `PERIPHERAL`, `OFF_TOPIC`) with matched/missing topic lists and reasoning. |
| **Accuracy Judge** | `app/agents/accuracy_agent.py` | Cross-checks facts against Reference Answer (priority 1), Source Document (priority 2), or RAG chunks (priority 3); detects contradictions (`CORRECT`, `PARTIALLY_CORRECT`, `INCORRECT`, `CONTRADICTORY`). |
| **Hallucination Detection Judge** | `app/agents/hallucination_agent.py` | Decomposes responses into discrete factual claims (`SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`), isolating exact flagged statements and evidence quotes. |
| **Completeness Judge** | `app/agents/m3_completeness_agent.py` | Extracts prompt sub-questions and expected facts from reference/source/RAG context; reports addressed, partial, and missing aspects. |
| **Weighted Verdict Engine** | `app/agents/m3_verdict_agent.py` | Normalizes scores, applies weighted formula, checks critical-failure overrides, outputs `Pass` / `Needs Improvement` / `Fail` with consolidated summary. |
| **Batch Evaluator** | `app/services/batch_evaluator.py` | CSV parsing, alias matching, row validation, fault-tolerant evaluation, progress tracking, aggregate statistics, and snapshot persistence. |
| **Analytics Dashboard Service** | `app/services/dashboard_service.py` | Aggregates real stored DB and batch records into KPIs, score distributions, omission distributions, recurring issues, batch trends, and AI system comparisons. |
| **PDF Report Service** | `app/services/pdf_report_service.py` | Generates formatted PDF reports via ReportLab with KPI tables, embedded bar/verdict charts, recommendations, summary tables, and wrapped per-response reasoning. |

---

## 3. Scoring Model & Verdict Thresholds

All dimension scores are normalized to `[0.0, 1.0]`. Hallucination Risk is inverted into **Groundedness** (`1.0 - hallucination_score`):

$$\text{Weighted Overall Score} = 0.35 \times \text{Accuracy} + 0.25 \times (1 - \text{Hallucination}) + 0.25 \times \text{Relevance} + 0.15 \times \text{Completeness}$$

| Verdict | Criteria |
| :--- | :--- |
| **`Pass`** | Overall `≥ 0.72`, hallucination risk `≤ 0.25`, accuracy `≥ 0.70`, completeness `≥ 0.60`, and no critical failure. |
| **`Needs Improvement`** | No critical failure, but partial accuracy, partial completeness, or moderate hallucination risk (`0.25 – 0.49`). |
| **`Fail`** | Overall `< 0.48`, **or** critical failure: severe hallucination `≥ 0.50`, factual contradiction, off-topic relevance `< 0.25`, accuracy `< 0.15`, or low accuracy (`< 0.30`) with hallucination risk (`≥ 0.25`). |

---

## 4. Data Models

- **`SubmissionRequest`**: `question` (required, 3–2000 chars), `ai_response` (required, 2–10000 chars), `reference_answer` (optional), `source_document` (optional).
- **`EvaluationRecord` (SQLite)**: `id`, `question`, `ai_response`, `reference_answer`, `source_document`, `status`, `created_at`, `retrieved_contexts` (JSON), `relevance_score`, `accuracy_score`, `hallucination_score`, `completeness_score`, `overall_confidence_score`, `verdict`, `agent_feedback` (JSON).
- **`BatchJobResponse`**: `batch_id`, `filename`, `status`, `progress_pct`, `processed_rows`, `total_rows`, `summary` (`BatchSummaryStats`), `results` (`List[BatchItemResult]`).

---

## 5. REST API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status and enabled capabilities. |
| `POST` | `/api/submissions` | Store a single evaluation submission. |
| `GET` | `/api/submissions` | List stored submissions. |
| `POST` | `/api/knowledge-base/retrieve` | Top-K semantic search over indexed TruthfulQA/SQuAD chunks. |
| `GET` | `/api/knowledge-base/stats` | Vector index status and chunk counts. |
| `POST` | `/api/m3/evaluate` | Execute full multi-agent evaluation (single response). |
| `POST` | `/api/m3/batch/upload` | Upload `.csv` file for automated batch evaluation. |
| `GET` | `/api/m3/batch/jobs` | List stored batch jobs. |
| `GET` | `/api/m3/batch/jobs/{batch_id}` | Fetch detailed batch job results and summary stats. |
| `GET` | `/api/m3/batch/sample-csv` | Download sample CSV template. |
| `GET` | `/api/dashboard/overview` | Filtered analytics overview, distributions, trends, AI system comparisons, and drill-down records. |
| `GET` | `/api/dashboard/report/pdf` | Export structured PDF summary report matching active dashboard filters. |
| `GET` | `/api/dashboard/batch/{batch_id}/report/pdf` | Export structured PDF summary report for a specific batch evaluation job. |

---

## 6. Supported CSV Format

Required columns: `question`, `ai_response` (aliases: `prompt`, `response`, `answer`).  
Optional columns: `response_id`, `reference_answer`, `source_document`, `ai_system`.  
Invalid/blank rows are recorded with status `INVALID` and an error message without aborting the batch.

---

## 7. Dashboard Metrics & PDF Report Structure

- **Dashboard Calculations:** All KPIs (total evaluated, Pass/Needs Improvement/Fail counts & %, average scores, hallucination frequency, omission distribution, top recurring issues, batch trends, and AI system comparison) are dynamically computed from stored SQLite and batch records.
- **PDF Report Sections:**
  1. Executive Summary & KPI Table
  2. Embedded Average Dimension Bar Chart & Verdict Distribution Bar
  3. Data-Driven Improvement Recommendations
  4. Per-Response Evaluation Summary Table (with repeating headers)
  5. Detailed Breakdown (question, response, summary, per-agent reasoning, flagged claims, missing aspects, and supporting evidence)

---

## 8. Running & Validating

```powershell
# Initialize Knowledge Base
python scripts/seed_knowledge_base.py

# Run verification suites
python scripts/validate_retrieval.py
python scripts/run_tests.py
python scripts/validate_agent_consistency.py
python scripts/validate_milestone3.py
python scripts/validate_e2e.py

# Launch server
python -m uvicorn app.m3_app:app --host 127.0.0.1 --port 8000 --reload
```
