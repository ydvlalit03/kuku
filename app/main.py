import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from app.api import promos, runs, shows, views
from app.config import get_settings, llm_ready, openai_settings
from app.db.models import Run, Show
from app.db.session import SessionLocal, get_db
from app.ingest import ingest_show, load_dir
from app.jobs import JobQueue
from app.llm.client import FakeClient, GeminiClient
from app.llm.openai_compat import OpenAICompatClient
from app.pipeline.orchestrator import run_pipeline
from app.seed import import_run

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("promo_finder")
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_show"
SAMPLE_NAME = "I Married a Broken Soldier. He was a Duke"
SEED_RUN = Path(__file__).resolve().parents[1] / "data" / "seed" / "seed_run.json"


def llm_available() -> bool:
    return llm_ready(get_settings())


_client = None


def make_client():
    """One shared client per process, so key cooldowns and rate buckets carry across runs."""
    global _client
    s = get_settings()
    if s.llm_provider == "fake":
        return FakeClient(SessionLocal)
    if not llm_ready(s):
        return None
    if _client is None and s.llm_provider in ("huggingface", "openai"):
        _client = OpenAICompatClient(SessionLocal, **openai_settings(s), rpm=s.openai_rpm,
                                     timeout_s=s.openai_timeout_s, json_mode=s.openai_json_mode,
                                     label=s.llm_provider)
    if _client is None:
        _client = GeminiClient(SessionLocal, api_keys=s.api_keys, models=s.model_list, rpm=s.gemini_rpm,
                               timeout_s=s.gemini_timeout_s)
    return _client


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
                if SEED_RUN.exists():
                    try:
                        run_id = import_run(db, show.id, json.loads(SEED_RUN.read_text()))
                        log.info("imported seed run as run %s", run_id)
                        return []
                    except Exception:
                        db.rollback()
                        log.exception("seed run import failed; start a run from /new")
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
    s = get_settings()
    body = {"status": "ok" if db_status == "ok" else "degraded", "database": db_status,
            "llm": s.llm_provider if llm_available() else "not configured",
            "gemini_keys": len(s.api_keys), "gemini_models": s.model_list}
    if (o := openai_settings(s)) is not None:
        body["openai_compat"] = {"base_url": o["base_url"], "models": o["models"]}
    if _client is not None:
        body["router"] = _client.status()  # key labels and masked keys only
    return JSONResponse(body, status_code=200 if db_status == "ok" else 503)
