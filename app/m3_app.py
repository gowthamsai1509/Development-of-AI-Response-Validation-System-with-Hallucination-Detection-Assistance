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

# Ensure SQLite tables exist
init_db()

app = FastAPI(
    title=f"{settings.PROJECT_NAME} (Milestone 3)",
    version="3.0.0-milestone3",
    description=(
        "Complete AI Response Validation System with Completeness Judge, Weighted Verdict Agent "
        "(Pass / Needs Improvement / Fail), Per-Dimension Results Display, and CSV Batch Evaluation Module. "
        "Preserves all Milestone 1 & 2 endpoints unchanged."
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

# Include new Milestone 3 router
app.include_router(milestone3_router)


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
        "version": "3.0.0-milestone3",
        "features": [
            "milestone1_knowledge_base_rag",
            "milestone2_relevance_accuracy_hallucination_agents",
            "milestone3_completeness_judge",
            "milestone3_weighted_verdict_agent",
            "milestone3_per_dimension_display",
            "milestone3_csv_batch_evaluation",
        ],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.m3_app:app", host="127.0.0.1", port=8000, reload=True)
