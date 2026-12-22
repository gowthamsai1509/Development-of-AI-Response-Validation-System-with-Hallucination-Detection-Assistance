import inspect
from pathlib import Path

# Compatibility shim for environments with FastAPI 0.115 + Starlette 1.x
# (Starlette 1.x removed deprecated on_startup/on_shutdown kwargs from Router.__init__)
import starlette.routing as _starlette_routing
_router_sig = inspect.signature(_starlette_routing.Router.__init__)
if "on_startup" not in _router_sig.parameters:
    _orig_router_init = _starlette_routing.Router.__init__

    def _compat_router_init(self, *args, on_startup=None, on_shutdown=None, **kwargs):
        _orig_router_init(self, *args, **kwargs)
        self.on_startup = list(on_startup or [])
        self.on_shutdown = list(on_shutdown or [])


    _starlette_routing.Router.__init__ = _compat_router_init

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse


from app.config import settings
from app.database.connection import init_db
from app.api import submission_router, evaluation_router, knowledge_base_router
from app.api.routes_milestone3 import router as milestone3_router
from app.api.routes_dashboard import router as dashboard_router

# Ensure SQLite tables exist
init_db()

app = FastAPI(
    title=settings.PROJECT_NAME,
    version="1.0.0",
    description=(
        "Automated AI Response Validation System with RAG-grounded multi-agent evaluation: "
        "Relevance, Accuracy, claim-level Hallucination Detection, Completeness, "
        "Weighted Verdict (Pass / Needs Improvement / Fail), and CSV Batch Evaluation."
    ),
)
# Starlette 1.x compatibility attribute for FastAPI 0.115
if not hasattr(app, "max_body_size"):
    app.max_body_size = None


static_dir = Path(__file__).resolve().parent / "static"
m3_static_dir = static_dir / "m3"

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Include existing Milestone 1 & 2 routers unchanged
app.include_router(submission_router)
app.include_router(evaluation_router)
app.include_router(knowledge_base_router)

# Include new evaluation & batch router + analytics dashboard & PDF export router
app.include_router(milestone3_router)
app.include_router(dashboard_router)


@app.get("/", include_in_schema=False)
def serve_m3_home():
    return FileResponse(str(m3_static_dir / "index.html"))


@app.get("/m3", include_in_schema=False)
def serve_m3_alias():
    return FileResponse(str(m3_static_dir / "index.html"))


@app.get("/m1-m2", include_in_schema=False)
def serve_legacy_ui():
    return FileResponse(str(static_dir / "index.html"))


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": "1.0.0",
        "capabilities": [
            "rag_reference_knowledge_base",
            "relevance_judge",
            "accuracy_judge",
            "claim_level_hallucination_detection",
            "completeness_judge",
            "weighted_verdict_engine",
            "csv_batch_evaluation",
            "evaluation_scoring_dashboard",
            "pdf_report_export",
        ],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.m3_app:app", host="127.0.0.1", port=8000, reload=True)
