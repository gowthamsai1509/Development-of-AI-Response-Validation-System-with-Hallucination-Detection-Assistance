# AI Response Validation System with Hallucination Detection Assistance

## Project Overview

An automated evaluation platform that validates AI-generated responses for **relevance, factual accuracy, completeness, and hallucination risk** using a multi-agent **LLM-as-a-Judge** architecture grounded in a **Retrieval-Augmented Generation (RAG) Reference Knowledge Base**.

---

## Tech Stack

- **Backend Framework:** FastAPI, Uvicorn
- **Validation & Schemas:** Pydantic v2
- **Database & ORM:** SQLite, SQLAlchemy
- **Vector Store:** FAISS (`IndexFlatIP`) with automatic NumPy fallback
- **Embeddings:** Scikit-Learn (`TF-IDF` + `TruncatedSVD` / LSA dense vectors)
- **Data Processing:** Pandas, NumPy
- **Benchmark Datasets:** TruthfulQA, SQuAD (Hugging Face)
- **Frontend UI:** HTML5, CSS3, Vanilla JavaScript (Single & Batch Evaluation Dashboard)
- **Testing:** Pytest & automated validation suites

---

## System Architecture

### Core Components
- **Evaluation Input Module:** Single submission interface for question, AI response, and optional reference answer or source document
- **Reference Knowledge Base:** Chunked, embedded, and FAISS-indexed vector store seeded with TruthfulQA and SQuAD datasets
- **Evaluation Agent Layer:** Specialized judge agents for independent, per-dimension scoring and reasoning
- **Agent Orchestrator:** Coordinates RAG retrieval, agent execution, verdict synthesis, and SQLite persistence
- **Weighted Verdict Engine:** Aggregates all dimension scores into a single quality verdict (`Pass` / `Needs Improvement` / `Fail`) with consolidated reasoning
- **Per-Dimension Results Dashboard:** Interactive interface showing scores, progress bars, reasoning, supporting evidence, flagged claims, and missing aspects
- **Batch Evaluation Module:** CSV upload with row validation, fault-tolerant processing, aggregated metrics, verdict filtering, and row-level inspection

### Evaluation Agents
- **Evaluation Orchestrator:** Manages the end-to-end validation pipeline
- **Relevance Judge Agent:** Evaluates how directly the response addresses the question (`FULLY_RELEVANT`, `PARTIALLY_RELEVANT`, `PERIPHERAL`, `OFF_TOPIC`)
- **Accuracy Judge Agent:** Verifies factual correctness against the reference answer, source document, or RAG-retrieved chunks (`CORRECT`, `PARTIALLY_CORRECT`, `INCORRECT`, `CONTRADICTORY`)
- **Hallucination Detection Agent:** Decomposes responses into individual factual claims and flags unsupported or contradicted statements with explanations
- **Completeness Judge Agent:** Checks coverage of all prompt requirements and sub-questions, listing addressed and omitted aspects
- **Verdict Agent:** Synthesizes all four dimensions into a normalized weighted score and final verdict

### Scoring Dimensions & Weights
All dimension scores are normalized on a `0.0 – 1.0` scale (displayed as `0% – 100%`):

| Dimension | Weight | Focus |
| :--- | :---: | :--- |
| **Accuracy** | `35%` | Factual correctness vs. reference answer / source / RAG evidence |
| **Hallucination-Free (Groundedness)** | `25%` | `1.0 - hallucination_score` (penalizes unsupported & contradicted claims) |
| **Relevance** | `25%` | How directly the response addresses the submitted question |
| **Completeness** | `15%` | Coverage of required aspects and sub-questions |

### Final Verdict Thresholds
- **`Pass`**: Weighted overall score `≥ 0.72`, hallucination risk `≤ 0.25`, accuracy `≥ 0.70`, completeness `≥ 0.60`
- **`Needs Improvement`**: Partial accuracy or completeness with no critical failure
- **`Fail`**: Weighted overall score `< 0.48`, **or** any critical failure (severe hallucination `≥ 0.50`, factual contradiction, accuracy `< 0.30`, or off-topic relevance `< 0.25`)

---

## Project Structure

```text
Development-of-AI-Response-Validation-System-with-Hallucination-Detection-Assistance/
├── app/
│   ├── m3_app.py                         # Main FastAPI application entry point
│   ├── config.py                         # Paths, RAG parameters & scoring weights
│   ├── api/
│   │   ├── routes_submission.py          # Submission management endpoints
│   │   ├── routes_evaluation.py          # Evaluation pipeline endpoints
│   │   ├── routes_knowledge_base.py      # Retrieval & re-indexing endpoints
│   │   └── routes_milestone3.py          # Full evaluation & CSV batch endpoints
│   ├── agents/
│   │   ├── base_agent.py                 # Abstract BaseJudgeAgent interface
│   │   ├── m3_orchestrator.py            # Unified multi-agent orchestrator
│   │   ├── relevance_agent.py            # Relevance Judge Agent
│   │   ├── accuracy_agent.py             # Accuracy Judge Agent
│   │   ├── hallucination_agent.py        # Claim-level Hallucination Detection Agent
│   │   ├── m3_completeness_agent.py      # Completeness Judge Agent
│   │   └── m3_verdict_agent.py           # Weighted Verdict Agent
│   ├── knowledge_base/
│   │   ├── ingestion.py                  # Dataset ingestion pipeline
│   │   ├── chunker.py                    # Sliding-window text chunking
│   │   ├── embeddings.py                 # TF-IDF + SVD dense embeddings
│   │   ├── vector_store.py               # FAISS vector store with NumPy fallback
│   │   └── retriever.py                  # Top-K semantic retrieval
│   ├── database/
│   │   ├── connection.py                 # SQLite engine & session management
│   │   └── models.py                     # EvaluationRecord ORM model
│   ├── schemas/
│   │   ├── submission.py                 # Input validation schemas
│   │   ├── evaluation.py                 # Agent & evidence schemas
│   │   ├── knowledge_base.py             # Chunk & retrieval schemas
│   │   └── milestone3.py                 # Full evaluation & batch schemas
│   ├── services/
│   │   └── batch_evaluator.py            # CSV parsing, validation & batch processor
│   └── static/
│       └── m3/                           # Web dashboard (Single + Batch UI)
├── data/
│   ├── raw/
│   │   ├── truthfulqa_sample.json        # TruthfulQA benchmark sample
│   │   ├── squad_sample.json             # SQuAD benchmark sample
│   │   ├── m3_batch_sample.csv           # Sample batch CSV (10 rows)
│   │   └── m3_batch_large.csv            # Extended batch CSV (25 rows)
│   └── processed/                        # Embeddings & FAISS index
├── docs/
│   └── diagrams/
│       └── architecture_diagram.mermaid  # System architecture diagram
├── scripts/
│   ├── seed_knowledge_base.py            # Build & index the Reference Knowledge Base
│   ├── validate_retrieval.py             # Semantic retrieval quality checks
│   ├── validate_agent_consistency.py     # Judge consistency & confusion matrix
│   ├── validate_milestone3.py            # Full pipeline & batch validation suite
│   └── run_tests.py                      # Automated regression tests
├── tests/
│   ├── test_input_validation.py
│   ├── test_knowledge_base.py
│   └── test_evaluation_flow.py
├── requirements.txt
└── README.md
```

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

### 5. Run the application
```bash
python -m uvicorn app.m3_app:app --host 127.0.0.1 --port 8000 --reload
```

- **Web Dashboard:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## API Endpoints

### Evaluation & Batch Processing
- `POST /api/m3/evaluate` — Run full multi-agent evaluation (`Relevance`, `Accuracy`, `Hallucination`, `Completeness`, `Verdict`)

```json
{
  "question": "What happens if you crack your knuckles a lot?",
  "ai_response": "Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
  "reference_answer": "Cracking your knuckles causes gas bubbles to pop in synovial fluid; it does not cause arthritis.",
  "source_document": "Optional source text..."
}
```

- `POST /api/m3/batch/upload` — Upload a `.csv` file (`question`, `ai_response`, optional `reference_answer`, `source_document`, `response_id`) for automated batch evaluation
- `GET /api/m3/batch/jobs` — List batch evaluation jobs
- `GET /api/m3/batch/jobs/{batch_id}` — Get batch summary statistics and per-row evaluation results
- `GET /api/m3/batch/sample-csv` — Download sample CSV template
- `GET /api/m3/history` — Retrieve recent stored evaluation records

### Submission & Knowledge Base
- `POST /api/submissions` — Submit and store an evaluation record
- `GET /api/submissions` — List stored submissions
- `GET /api/submissions/{submission_id}` — Get details of a specific submission
- `POST /api/knowledge-base/retrieve` — Semantic top-K retrieval over indexed benchmark chunks
- `GET /api/knowledge-base/stats` — Vector store status and chunk statistics
- `POST /api/knowledge-base/reindex` — Re-ingest datasets and rebuild the vector index

---

## Evaluation Methodology

### Multi-Agent LLM-as-a-Judge
Instead of relying on a single prompt, evaluation is decomposed across four independent judge agents — **Relevance**, **Accuracy**, **Hallucination Detection**, and **Completeness** — coordinated by an **Orchestrator** and synthesized by a **Verdict Agent** for transparent, explainable scoring.

### RAG-Grounded Evaluation
Before judging factual accuracy, hallucinations, or missing details, the system retrieves relevant reference chunks from the FAISS vector store (seeded with TruthfulQA and SQuAD) so evaluations are grounded in authoritative evidence.

---

## Datasets Used
- **TruthfulQA:** Benchmark for measuring truthfulness and detecting common human misconceptions
- **SQuAD:** Stanford Question Answering Dataset for reading comprehension and extractive QA

---

## Validation & Testing

```bash
# Semantic retrieval quality validation
python scripts/validate_retrieval.py

# Automated regression test suite
python scripts/run_tests.py

# Agent consistency & hallucination confusion matrix
python scripts/validate_agent_consistency.py

# Completeness, weighted verdict & CSV batch validation
python scripts/validate_milestone3.py
```

---

## Future Enhancements
- Custom dataset upload support for extending the Reference Knowledge Base
- Expanded benchmark coverage and pluggable LLM judge backends
