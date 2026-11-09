"""Export a finished run to JSON and import it into a fresh database (data/seed/seed_run.json).

Event IDs are stable (E01-041), so a run exported from one database maps onto the same show
parsed in another. A seeded run costs no Gemini quota.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Candidate, Judgment, Promo, Run, ShowBible

SEED_VERSION = 1
JUDGMENT_FIELDS = ("hook_s", "cliff_s", "stand_s", "hook", "cliffhanger", "why", "weakness", "failure_tags", "judged_by",
                   "detail_json")


def export_run(db: Session, run_id: int) -> dict:
    run = db.get(Run, run_id)
    if run is None or run.status != "done":
        raise ValueError("only finished runs can be exported")
    cands = db.scalars(select(Candidate).where(Candidate.run_id == run_id).order_by(Candidate.id)).all()
    index = {c.id: i for i, c in enumerate(cands)}
    promos = db.scalars(select(Promo).where(Promo.run_id == run_id).order_by(Promo.rank)).all()
    bibles = db.scalars(select(ShowBible).where(ShowBible.show_id == run.show_id)).all()
    return {
        "seed_version": SEED_VERSION,
        "source_run_id": run.id,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "config": run.config_json,
        "prompt_versions": run.prompt_versions,
        "progress": run.progress,
        "show_bibles": [{"prompt_version": b.prompt_version, "json": b.json} for b in bibles],
        "candidates": [{
            "source": c.source, "episode": c.episode, "segments_json": c.segments_json, "duration_s": c.duration_s,
            "status": c.status, "reject_reason": c.reject_reason, "meta_json": c.meta_json,
            "judgment": {f: getattr(c.judgment, f) for f in JUDGMENT_FIELDS} if c.judgment else None,
        } for c in cands],
        "promos": [{"candidate": index[p.candidate_id], "rank": p.rank, "final_score": p.final_score,
                    "rank_reason": p.rank_reason} for p in promos],
    }


def import_run(db: Session, show_id: int, data: dict) -> int:
    if data.get("seed_version") != SEED_VERSION:
        raise ValueError(f"unsupported seed version {data.get('seed_version')}")
    progress = dict(data.get("progress") or {})
    progress["notes"] = list(progress.get("notes", [])) + [f"imported from seed (source run {data.get('source_run_id')})"]
    now = datetime.now(timezone.utc)
    run = Run(show_id=show_id, status="done", stage="rank", progress=progress, config_json=data["config"],
              prompt_versions=data["prompt_versions"], started_at=now, finished_at=now)
    db.add(run)
    db.flush()
    for b in data.get("show_bibles", []):
        exists = db.scalar(select(ShowBible.id).where(ShowBible.show_id == show_id,
                                                      ShowBible.prompt_version == b["prompt_version"]))
        if not exists:
            db.add(ShowBible(show_id=show_id, prompt_version=b["prompt_version"], json=b["json"]))
    ids: list[int] = []
    for c in data["candidates"]:
        cand = Candidate(run_id=run.id, source=c["source"], episode=c["episode"], segments_json=c["segments_json"],
                         duration_s=c["duration_s"], status=c["status"], reject_reason=c["reject_reason"],
                         meta_json=c["meta_json"])
        db.add(cand)
        db.flush()
        if c.get("judgment"):
            db.add(Judgment(candidate_id=cand.id, **{f: c["judgment"].get(f) for f in JUDGMENT_FIELDS
                                                     if f in c["judgment"]}))
        ids.append(cand.id)
    for p in data["promos"]:
        db.add(Promo(run_id=run.id, candidate_id=ids[p["candidate"]], rank=p["rank"], final_score=p["final_score"],
                     rank_reason=p["rank_reason"]))
    db.commit()
    return run.id
