from fastapi import APIRouter, Body, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_jobs, require_admin
from app.api.serializers import run_out
from app.config import get_settings
from app.db.models import Run, Show
from app.db.session import get_db
from app.pipeline.orchestrator import LLMRequired, resolve_config
from app.seed import export_run

router = APIRouter(tags=["runs"])
ACTIVE = ("queued", "running")


def _ensure_no_active(db: Session, show_id: int, exclude: int | None = None) -> None:
    q = select(Run.id).where(Run.show_id == show_id, Run.status.in_(ACTIVE))
    if exclude:
        q = q.where(Run.id != exclude)
    if active := db.scalar(q):
        raise HTTPException(409, f"run {active} is already active for this show")


@router.post("/shows/{show_id}/runs", dependencies=[Depends(require_admin)], status_code=202)
async def start_run(show_id: int, request: Request, body: dict | None = Body(None), db: Session = Depends(get_db),
                    jobs=Depends(get_jobs)):
    if not db.get(Show, show_id):
        raise HTTPException(404, "show not found")
    _ensure_no_active(db, show_id)
    try:
        cfg = resolve_config(body, get_settings(), request.app.state.llm_available())
    except LLMRequired as e:
        raise HTTPException(422, str(e)) from e
    if (llm := request.app.state.current_llm()) is not None:
        cfg["llm"] = llm.public()  # which provider/models this run was started with (no keys)
    run = Run(show_id=show_id, status="queued", config_json=cfg, prompt_versions=cfg["prompt_versions"],
              progress={"notes": cfg["notes"]} if cfg["notes"] else {})
    db.add(run)
    db.commit()
    await jobs.enqueue(run.id)
    return run_out(run)


@router.get("/runs/{run_id}")
def get_run(run_id: int, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run_out(run)


@router.get("/runs/{run_id}/export")
def export(run_id: int, db: Session = Depends(get_db)):
    """Full run as seed JSON (save as data/seed/seed_run.json)."""
    try:
        return export_run(db, run_id)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@router.post("/runs/{run_id}/resume", dependencies=[Depends(require_admin)], status_code=202)
async def resume_run(run_id: int, db: Session = Depends(get_db), jobs=Depends(get_jobs)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "run not found")
    if run.status == "done":
        raise HTTPException(409, "run already finished")
    if run.status in ACTIVE:
        raise HTTPException(409, "run is already active")
    _ensure_no_active(db, run.show_id, exclude=run.id)
    run.status = "queued"
    db.commit()
    await jobs.enqueue(run.id)
    return run_out(run)
