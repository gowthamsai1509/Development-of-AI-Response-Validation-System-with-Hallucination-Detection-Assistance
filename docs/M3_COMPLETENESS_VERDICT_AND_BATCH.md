# Milestone 3: Completeness Judge, Weighted Verdict, Results Display & Batch Evaluation

**Project Title:** Development of AI Response Validation System with Hallucination Detection Assistance  
**Program:** Infosys Springboard  
**Status:** Milestone 3 Implemented (Zero edits to existing Milestone 1 & 2 files)

---

## 1. Zero-Disruption Design Strategy

All existing Milestone 1 and Milestone 2 files remain **100% untouched**. Milestone 3 is built cleanly as modular additive components that reuse the existing `RAGRetriever`, `RelevanceJudgeAgent`, `AccuracyJudgeAgent`, `HallucinationDetectionAgent`, and SQLite `EvaluationRecord` table:

| Component | File Path | Purpose |
| :--- | :--- | :--- |
| **M3 Schemas** | `app/schemas/milestone3.py` | Structured Pydantic models for Completeness, Verdict, full M3 result, and Batch CSV jobs. |
| **Completeness Judge Agent (M3.1)** | `app/agents/m3_completeness_agent.py` | Sub-question/requirement extraction, omission detection, and completeness scoring rubric. |
| **Weighted Verdict Agent (M3.2)** | `app/agents/m3_verdict_agent.py` | Normalized weighted scoring model producing `Pass`, `Needs Improvement`, or `Fail` with critical overrides. |
| **M3 Orchestrator** | `app/agents/m3_orchestrator.py` | Connects RAG + all 4 judges + Verdict Agent and persists results to SQLite. |
| **Batch Evaluation Service (M3.4)** | `app/services/batch_evaluator.py` | CSV parsing, validation, fault-tolerant row-by-row evaluation, progress tracking, and aggregate stats. |
| **M3 REST API Router** | `app/api/routes_milestone3.py` | `/api/m3/evaluate`, `/api/m3/batch/upload`, `/api/m3/batch/jobs`, `/api/m3/batch/sample-csv`, `/api/m3/history`. |
| **M3 FastAPI Entrypoint** | `app/m3_app.py` | Serves M3 Dashboard at `/` & `/m3`, preserves M1/M2 Dashboard at `/m1-m2`, mounts all routers. |
| **Per-Dimension & Batch UI (M3.3/M3.4)** | `app/static/m3/` | Clean tabbed dashboard with progress bars, claims, omissions, evidence, CSV upload, stats & detail modal. |
| **Sample CSV Datasets** | `data/raw/m3_batch_sample.csv`, `data/raw/m3_batch_large.csv` | Small (10 rows) and large (25 rows) CSVs covering valid, incomplete, hallucinated, off-topic, and invalid rows. |
| **Validation Suite** | `scripts/validate_milestone3.py` | Automated verification across M3.1, M3.2, M3.3, and M3.4. |

---

## 2. M3.1 — Completeness Judge Agent

1. **Requirement Extraction:** Splits compound questions into sub-questions/aspects and extracts expected facts from the highest-priority source available:
   - Priority 1: **User Reference Answer**
   - Priority 2: **User Source Document**
   - Priority 3: **RAG-Retrieved Knowledge Base Chunks** (via FAISS)
2. **Scoring Scale & Levels:**
   - **`COMPLETE` (0.80 – 1.00):** All or nearly all identified requirements are covered.
   - **`PARTIALLY_COMPLETE` (0.45 – 0.79):** Some aspects answered, specific details or sub-questions omitted.
   - **`SUBSTANTIALLY_INCOMPLETE` (0.00 – 0.44):** Very brief, truncated, or misses core answer elements.
3. **Structured Output:** `score`, `level`, `source_used`, `identified_requirements`, `addressed_aspects`, `partially_addressed_aspects`, `missing_aspects`, `reasoning`, `flags`.

---

## 3. M3.2 — Verdict Agent & Weighted Scoring Model

All dimension scores are normalized to `[0.0, 1.0]`, and Hallucination Risk is converted to **Groundedness** (`1.0 - hallucination_score`):

$$\text{Weighted Overall Score} = 0.35 \times \text{Accuracy} + 0.25 \times (1 - \text{Hallucination}) + 0.25 \times \text{Relevance} + 0.15 \times \text{Completeness}$$

### Verdict Decision Rules
| Final Verdict | Rule |
| :--- | :--- |
| **`Fail`** | Any critical failure (**severe hallucination ≥ 50%**, **factual contradiction**, **accuracy < 30%**, **off-topic relevance < 25%**) OR weighted overall score **< 48%**. |
| **`Pass`** | Weighted overall score **≥ 72%**, hallucination risk **≤ 25%**, accuracy **≥ 70%**, and completeness **≥ 60%**. |
| **`Needs Improvement`** | All other cases (e.g., correct topic and low hallucination, but missing details or partial accuracy). |

Outputs include per-dimension contributions, `critical_failures`, `strengths`, `weaknesses`, `major_issues`, and a `consolidated_reasoning` summary.

---

## 4. M3.3 — Per-Dimension Scoring & Results Display

The Milestone 3 Dashboard (`http://127.0.0.1:8000`) presents:
- Color-coded **Final Quality Verdict** banner (`Pass` green, `Needs Improvement` amber, `Fail` red) and weighted overall score.
- **Consolidated Verdict Summary** highlighting strengths, weaknesses, and major issues.
- **4 Per-Dimension Cards** (Relevance, Accuracy, Hallucination Risk, Completeness) with score progress bars, tier badges, reasoning, supporting evidence, and missing/omitted aspects.
- **Claim-by-Claim Hallucination Breakdown** isolating `SUPPORTED`, `UNSUPPORTED`, and `CONTRADICTED` statements.
- **RAG Grounding Citations** showing retrieved Knowledge Base snippets and similarity scores.

---

## 5. M3.4 — Batch Evaluation Module

- Accepts `.csv` files with columns: `question` (required), `ai_response` (required), `reference_answer` (optional), `source_document` (optional), `response_id` (optional).
- Validates every row before running the orchestrator; **invalid/malformed rows are flagged cleanly without stopping the batch**.
- Tracks job status & progress (`PROCESSING` → `COMPLETED`, `0%` → `100%`) and persists snapshots in `data/processed/m3_batches/`.
- Computes aggregated batch statistics:
  - Total / Valid / Evaluated / Invalid / Failed rows
  - `Pass` / `Needs Improvement` / `Fail` counts
  - Hallucination frequency (`%`)
  - Average Relevance, Accuracy, Hallucination, Completeness, and Overall scores
- Displays a filterable table with an **Inspect** button on every row to open full per-dimension reasoning, evidence, flagged claims, and missing aspects.

---

## 6. How to Run Milestone 3

```powershell
# 1. Run Milestone 3 automated validation suite
python scripts/validate_milestone3.py

# 2. Launch Milestone 3 server (keeps M1/M2 UI at /m1-m2)
python -m uvicorn app.m3_app:app --host 127.0.0.1 --port 8000 --reload
```

- **Milestone 3 Dashboard (Single + Batch):** `http://127.0.0.1:8000`
- **Original Milestone 1 & 2 UI (untouched):** `http://127.0.0.1:8000/m1-m2`
- **Swagger Interactive API Docs:** `http://127.0.0.1:8000/docs`
