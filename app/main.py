import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from app.api import promos, runs, shows, views
from app.config import get_settings
from app.db.models import Run, Show
from app.db.session import SessionLocal, get_db
from app.ingest import ingest_show, load_dir
from app.jobs import JobQueue
from app.llm.client import GeminiClient
from app.pipeline.orchestrator import resolve_config, run_pipeline

log = logging.getLogger("promo_finder")
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_show"
SAMPLE_NAME = "I Married a Broken Soldier. He was a Duke"


def llm_available() -> bool:
    return bool(get_settings().gemini_api_key)


def make_client():
    s = get_settings()
    if not s.gemini_api_key:
        return None
    return GeminiClient(SessionLocal, api_key=s.gemini_api_key, model=s.gemini_model, rpm=s.gemini_rpm)


def startup_housekeeping() -> list[int]:
    """Returns run ids to enqueue once the worker starts."""
    with SessionLocal() as db:
        # The in-process queue does not survive a restart: active runs become resumable.
        db.execute(update(Run).where(Run.status.in_(("queued", "running"))).values(status="interrupted"))
        db.commit()
        if get_settings().seed_on_start and db.scalar(select(Show.id).limit(1)) is None and SAMPLE_DIR.exists():
            files = load_dir(SAMPLE_DIR)
            if files:
                show = ingest_show(db, SAMPLE_NAME, files)
                log.info("seeded sample show %s with %d files", show.id, len(files))
                # A rule-only run needs no key and no quota, so a reviewer sees promos on first visit.
                cfg = resolve_config({"use_llm": False}, get_settings(), llm_available=False)
                cfg["notes"] = ["seed run (rule-only) created on first boot"]
                run = Run(show_id=show.id, status="queued", config_json=cfg,
                          prompt_versions=cfg["prompt_versions"], progress={"notes": cfg["notes"]})
                db.add(run)
                db.commit()
                return [run.id]
    return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.llm_available = llm_available
    app.state.jobs = JobQueue(lambda run_id: run_pipeline(run_id, SessionLocal, make_client))
    pending: list[int] = []
    try:
        pending = startup_housekeeping()
    except Exception:  # never block boot (e.g. migrations not applied yet); /health reports the DB state
        log.exception("startup housekeeping failed")
    app.state.jobs.start()
    for run_id in pending:
        await app.state.jobs.enqueue(run_id)
    yield
    await app.state.jobs.stop()


app = FastAPI(title="Promo Finder", version="0.1.0", lifespan=lifespan)
app.include_router(shows.router)
app.include_router(runs.router)
app.include_router(promos.router)
app.include_router(views.router)


@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as e:  # noqa: BLE001
        db_status = f"error: {type(e).__name__}"
    body = {"status": "ok" if db_status == "ok" else "degraded", "database": db_status,
            "llm": "configured" if llm_available() else "rule-only"}
    return JSONResponse(body, status_code=200 if db_status == "ok" else 503)
