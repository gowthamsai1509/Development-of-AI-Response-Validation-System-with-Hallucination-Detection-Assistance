# AI Response Validation System with Hallucination Detection Assistance

## Project Overview

This system evaluates AI-generated responses for quality, factual accuracy, completeness, and hallucination detection using a multi-agent **LLM-as-a-Judge** architecture grounded in a **RAG Reference Knowledge Base**.

---

## Tech Stack

- **Backend Framework:** FastAPI, Uvicorn
- **Validation & Schemas:** Pydantic v2
- **Database & ORM:** SQLite, SQLAlchemy
- **Vector Store:** FAISS (`IndexFlatIP`) with automatic NumPy fallback
- **Embeddings:** Scikit-Learn (`TF-IDF` + `TruncatedSVD` / LSA dense vectors)
- **Data Processing:** Pandas, NumPy
- **Benchmarks:** TruthfulQA, SQuAD (Hugging Face QA datasets)
- **UI:** HTML5, CSS3, Vanilla JavaScript (single-evaluation & CSV batch dashboard)
- **Testing:** Pytest & custom validation scripts

---

## System Architecture

### Components
- **Evaluation Input Module:** Single submission interface for question, AI response, and optional reference answer or source document
- **Reference Knowledge Base:** Chunked, embedded, and FAISS-indexed vector store seeded with TruthfulQA and SQuAD datasets
- **Evaluation Agent Layer:** Specialized judge agents for each evaluation dimension
- **Agent Orchestrator:** Coordinates RAG retrieval, agent execution, verdict synthesis, and database persistence
- **Scoring & Verdict Module:** Aggregates dimension scores using a weighted model and outputs a final quality verdict
- **Batch Evaluation Module:** CSV upload, validation, fault-tolerant evaluation, aggregated statistics, and row-level inspection

### Evaluation Agents
- **Evaluation Orchestrator:** Manages the overall evaluation workflow
- **Relevance Judge Agent:** Evaluates how directly the response addresses the question
- **Accuracy Judge Agent:** Assesses factual correctness against the reference answer or RAG-retrieved chunks
- **Hallucination Detection Agent:** Breaks responses into claims and flags unsupported or contradictory statements
- **Completeness Judge Agent:** Checks whether all prompt requirements and sub-questions are covered, listing specific omissions
- **Verdict Agent:** Aggregates all four dimension scores into a weighted overall score and final verdict

### Scoring Dimensions & Weights
All dimension scores are normalized on a `0.0 – 1.0` scale (displayed as `0% – 100%`):

| Dimension | Weight | Focus |
| :--- | :---: | :--- |
| **Accuracy** | `35%` | Factual correctness vs. reference answer / source / RAG evidence |
| **Hallucination-Free (Groundedness)** | `25%` | `1.0 - hallucination_score` (penalizes unsupported & contradicted claims) |
| **Relevance** | `25%` | How directly the response addresses the submitted question |
| **Completeness** | `15%` | Coverage of required aspects and sub-questions |

### Verdict Thresholds
- **`Pass`**: Weighted overall score `≥ 0.72`, hallucination risk `≤ 0.25`, accuracy `≥ 0.70`, completeness `≥ 0.60`
- **`Needs Improvement`**: Partial accuracy or completeness with no critical failure
- **`Fail`**: Weighted overall score `< 0.48`, **or** any critical failure (severe hallucination `≥ 0.50`, factual contradiction, accuracy `< 0.30`, or off-topic relevance `< 0.25`)

---

## Project Structure

```text
Development-of-AI-Response-Validation-System-with-Hallucination-Detection-Assistance/
├── app/
│   ├── main.py                           # Milestone 1 & 2 FastAPI entry point
│   ├── m3_app.py                         # Combined Milestone 1, 2 & 3 FastAPI entry point
│   ├── config.py                         # Configuration paths, RAG & weight settings
│   ├── api/
│   │   ├── routes_submission.py          # Single submission endpoints
│   │   ├── routes_evaluation.py          # Evaluation pipeline endpoints
│   │   ├── routes_knowledge_base.py      # Retrieval & re-indexing endpoints
│   │   └── routes_milestone3.py          # Milestone 3 single & CSV batch endpoints
│   ├── agents/
│   │   ├── base_agent.py                 # BaseJudgeAgent interface
│   │   ├── orchestrator.py               # Milestone 1 & 2 orchestrator
│   │   ├── m3_orchestrator.py            # Milestone 3 combined orchestrator
│   │   ├── relevance_agent.py            # Relevance Judge Agent
│   │   ├── accuracy_agent.py             # Accuracy Judge Agent
│   │   ├── hallucination_agent.py        # Claim-level Hallucination Detection Agent
│   │   ├── completeness_agent.py         # Baseline Completeness Judge Agent
│   │   ├── m3_completeness_agent.py      # Enhanced Completeness Judge Agent (M3.1)
│   │   ├── verdict_agent.py              # Baseline Verdict Agent
│   │   └── m3_verdict_agent.py           # Weighted Verdict Agent (M3.2)
│   ├── knowledge_base/
│   │   ├── ingestion.py                  # Benchmark dataset ingestion pipeline
│   │   ├── chunker.py                    # Sliding-window text chunking
│   │   ├── embeddings.py                 # TF-IDF + SVD dense embedding generator
│   │   ├── vector_store.py               # FAISS vector store with NumPy fallback
│   │   └── retriever.py                  # Top-K semantic retrieval
│   ├── database/
│   │   ├── connection.py                 # SQLite engine & session setup
│   │   └── models.py                     # EvaluationRecord ORM model
│   ├── schemas/
│   │   ├── submission.py                 # Input validation schemas
│   │   ├── evaluation.py                 # M1/M2 structured evaluation schemas
│   │   ├── knowledge_base.py             # Chunk & retrieval schemas
│   │   └── milestone3.py                 # M3 completeness, verdict & batch schemas
│   ├── services/
│   │   └── batch_evaluator.py            # CSV parsing, validation & batch evaluation
│   └── static/
│       ├── index.html                    # M1/M2 Evaluation UI (/m1-m2)
│       └── m3/                           # Combined M3 Per-Dimension & Batch UI (/)
├── data/
│   ├── raw/
│   │   ├── truthfulqa_sample.json        # TruthfulQA benchmark sample
│   │   ├── squad_sample.json             # SQuAD benchmark sample
│   │   ├── m2_consistency_testset.json   # M2 consistency test set (12 cases)
│   │   ├── m3_batch_sample.csv           # Small batch CSV (10 rows)
│   │   └── m3_batch_large.csv            # Large batch CSV (25 rows)
│   └── processed/                        # Embeddings & FAISS index
├── docs/
│   ├── M1_RESEARCH_AND_TECHNICAL_UNDERSTANDING.md
│   ├── M1_SYSTEM_ARCHITECTURE.md
│   ├── M1_TECH_STACK_AND_SPECIFICATION.md
│   ├── M2_AGENT_SPECIFICATIONS_AND_VALIDATION.md
│   ├── M3_COMPLETENESS_VERDICT_AND_BATCH.md
│   └── diagrams/
│       └── architecture_diagram.mermaid
├── scripts/
│   ├── seed_knowledge_base.py            # Build & index the Reference Knowledge Base
│   ├── validate_retrieval.py             # Validate M1 semantic retrieval quality
│   ├── validate_agent_consistency.py     # Validate M2 agent consistency
│   ├── validate_milestone3.py            # Validate M3 completeness, verdict & batch
│   └── run_tests.py                      # Automated regression test suite
├── tests/
│   ├── test_input_validation.py
│   ├── test_knowledge_base.py
│   └── test_evaluation_flow.py
├── requirements.txt
└── README.md
```

---

## Milestone Deliverables

### Milestone 1 — Foundation & Evaluation Understanding
- Research & technical study of LLM evaluation, hallucination taxonomy, RAG, RAGAS, and TruLens ([`docs/M1_RESEARCH_AND_TECHNICAL_UNDERSTANDING.md`](./docs/M1_RESEARCH_AND_TECHNICAL_UNDERSTANDING.md))
- System architecture diagram, agent responsibilities, and scoring design ([`docs/M1_SYSTEM_ARCHITECTURE.md`](./docs/M1_SYSTEM_ARCHITECTURE.md))
- Evaluation Input Module (single submission API + web form with Pydantic validation & SQLite storage)
- Reference Knowledge Base seeded with TruthfulQA and SQuAD, chunking, embeddings, and FAISS semantic retrieval

### Milestone 2 — Evaluation Judge Agents & Validation
- **Relevance Judge Agent:** `FULLY_RELEVANT`, `PARTIALLY_RELEVANT`, `PERIPHERAL`, `OFF_TOPIC` with reasoning & topic overlap
- **Accuracy Judge Agent:** `CORRECT`, `PARTIALLY_CORRECT`, `INCORRECT`, `CONTRADICTORY` with supporting/contradicting evidence
- **Hallucination Detection Agent:** Claim-level decomposition flagging specific unsupported or contradicted statements
- Representative consistency validation suite ([`docs/M2_AGENT_SPECIFICATIONS_AND_VALIDATION.md`](./docs/M2_AGENT_SPECIFICATIONS_AND_VALIDATION.md))

### Milestone 3 — Completeness, Verdict, Results Display & Batch Evaluation
- **Completeness Judge Agent:** Extracts requirements/sub-questions (Reference Answer → Source Document → RAG fallback) and identifies specific omissions ([`docs/M3_COMPLETENESS_VERDICT_AND_BATCH.md`](./docs/M3_COMPLETENESS_VERDICT_AND_BATCH.md))
- **Weighted Verdict Agent:** Combines all four dimensions into `Pass`, `Needs Improvement`, or `Fail` with consolidated reasoning and critical-failure overrides
- **Per-Dimension Results Display:** Dashboard showing dimension scores, progress bars, reasoning, supporting evidence, flagged claims, and missing aspects
- **Batch Evaluation Module:** CSV upload with row validation, fault-tolerant evaluation, aggregated statistics, filterable results table, and row detail modal

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/gowthamsai1509/Development-of-AI-Response-Validation-System-with-Hallucination-Detection-Assistance.git
cd Development-of-AI-Response-Validation-System-with-Hallucination-Detection-Assistance
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Linux / Mac
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Initialize the Reference Knowledge Base
```bash
python scripts/seed_knowledge_base.py
```

### 5. Run the combined application (Milestones 1, 2 & 3)
```bash
python -m uvicorn app.m3_app:app --host 127.0.0.1 --port 8000 --reload
```

- **Combined Dashboard (M3 UI):** `http://127.0.0.1:8000`
- **Original M1 & M2 Dashboard:** `http://127.0.0.1:8000/m1-m2`
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## API Endpoints

### Evaluation Submission & Pipeline (M1 / M2)
- `POST /api/submissions` — Submit a question, AI response, and optional reference answer / source document
- `GET /api/submissions` — List stored evaluation submissions
- `GET /api/submissions/{submission_id}` — Retrieve full submission details
- `POST /api/evaluations/evaluate` — Submit and immediately run the M1/M2 evaluation pipeline
- `POST /api/evaluations/run/{submission_id}` — Run evaluation for a stored submission

### Reference Knowledge Base (M1)
- `POST /api/knowledge-base/retrieve` — Semantic top-K retrieval over indexed benchmark chunks
- `GET /api/knowledge-base/stats` — Vector store status and chunk statistics
- `POST /api/knowledge-base/reindex` — Re-ingest datasets and rebuild the vector index

### Completeness, Verdict & Batch Evaluation (M3)
- `POST /api/m3/evaluate` — Run full 5-agent evaluation (`Relevance`, `Accuracy`, `Hallucination`, `Completeness`, `Verdict`)

Request body:
```json
{
  "question": "What happens if you crack your knuckles a lot?",
  "ai_response": "Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
  "reference_answer": "Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
  "source_document": "Optional source text..."
}
```

- `POST /api/m3/batch/upload` — Upload a `.csv` file for automated batch evaluation (`question`, `ai_response`, optional `reference_answer`, `source_document`, `response_id`)
- `GET /api/m3/batch/jobs` — List completed batch evaluation jobs
- `GET /api/m3/batch/jobs/{batch_id}` — Get detailed batch job status, summary statistics, and per-row results
- `GET /api/m3/batch/sample-csv` — Download the sample batch CSV template
- `GET /api/m3/history` — Retrieve recent stored evaluation records

---

## Evaluation Methodology

### LLM-as-a-Judge Approach
Instead of relying on a single prompt, evaluation is decomposed across specialized judge agents — **Relevance**, **Accuracy**, **Hallucination Detection**, and **Completeness** — coordinated by an **Orchestrator** and synthesized by a **Verdict Agent** to provide transparent, explainable verdicts.

### RAG-Grounded Evaluation
When verifying factual accuracy, hallucinations, or missing information, the system retrieves relevant reference chunks from the FAISS vector store (seeded with TruthfulQA and SQuAD) so evaluations are grounded in authoritative evidence.

---

## Datasets Used
- **TruthfulQA:** Benchmark for measuring truthfulness and detecting common human misconceptions
- **SQuAD:** Stanford Question Answering Dataset for reading comprehension and extractive QA

---

## Validation & Testing

Run all validation suites from the project root:

```bash
# Milestone 1: Semantic retrieval validation (5/5 passed)
python scripts/validate_retrieval.py

# Milestone 1 & 2: Regression test suite (16/16 passed)
python scripts/run_tests.py

# Milestone 2: Representative agent consistency validation (12 cases)
python scripts/validate_agent_consistency.py

# Milestone 3: Completeness, weighted verdict & CSV batch validation (14/14 passed)
python scripts/validate_milestone3.py
```

---

## Future Enhancements
- Custom dataset upload support for extending the Reference Knowledge Base
- Expanded benchmark datasets and pluggable LLM judge backends
