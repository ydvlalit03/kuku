import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from app.api import promos, runs, settings_api, shows, views
from app.config import get_settings
from app.db.models import Run, Show
from app.db.session import SessionLocal, get_db
from app.ingest import ingest_show, load_dir
from app.jobs import JobQueue
from app.llm.registry import build_client, effective_config
from app.pipeline.orchestrator import run_pipeline
from app.seed import import_run

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("promo_finder")
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_show"
SAMPLE_NAME = "I Married a Broken Soldier. He was a Duke"
SEED_RUN = Path(__file__).resolve().parents[1] / "data" / "seed" / "seed_run.json"


def current_llm():
    with SessionLocal() as db:
        return effective_config(db)


def llm_available() -> bool:
    cfg = current_llm()
    return bool(cfg and cfg.ready())


_client = None
_client_fp: str | None = None


def make_client():
    """Client for the provider active right now (Settings page, else env). The client is shared across runs
    so key cooldowns and rate buckets carry over, and rebuilt only when the provider settings change."""
    global _client, _client_fp
    cfg = current_llm()
    if cfg is None or not cfg.ready():
        return None
    if cfg.kind == "fake":
        return build_client(cfg, SessionLocal)
    fp = cfg.fingerprint()
    if _client is None or fp != _client_fp:
        _client, _client_fp = build_client(cfg, SessionLocal), fp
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
    app.state.current_llm = current_llm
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
app.include_router(settings_api.router)
app.include_router(views.router)


@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as e:  # noqa: BLE001
        db_status = f"error: {type(e).__name__}"
    cfg = current_llm() if db_status == "ok" else None
    body = {"status": "ok" if db_status == "ok" else "degraded", "database": db_status,
            "llm": cfg.public() if cfg else None}
    if _client is not None and hasattr(_client, "status"):
        body["client"] = _client.status()  # key labels and masked keys only
    return JSONResponse(body, status_code=200 if db_status == "ok" else 503)
