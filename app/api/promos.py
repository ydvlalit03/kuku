import csv
import io

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.serializers import candidate_out, promo_out
from app.db.models import Candidate, Promo, Run
from app.db.session import get_db
from app.pipeline.common import load_show, render_event

router = APIRouter(tags=["promos"])

CSV_FIELDS = ["rank", "episode", "start", "end", "start_event_id", "end_event_id", "duration_s", "hook",
              "cliffhanger", "why", "rank_reason", "hook_score", "cliffhanger_score", "standalone_score",
              "final_score", "weakness", "failure_tags", "source"]


def _run_or_404(db: Session, run_id: int) -> Run:
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run


def promos_csv(promos: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for p in promos:
        segs = p["segments"]
        w.writerow({
            "rank": p["rank"], "episode": "+".join(str(s["episode"]) for s in segs),
            "start": " | ".join(s["start"] for s in segs), "end": " | ".join(s["end"] for s in segs),
            "start_event_id": " | ".join(s["start_event_id"] for s in segs),
            "end_event_id": " | ".join(s["end_event_id"] for s in segs),
            "duration_s": p["duration_s"], "hook": p["hook"], "cliffhanger": p["cliffhanger"], "why": p["why"],
            "rank_reason": p["rank_reason"], "hook_score": p["scores"].get("hook"),
            "cliffhanger_score": p["scores"].get("cliffhanger"), "standalone_score": p["scores"].get("standalone"),
            "final_score": p["scores"]["final"], "weakness": p["weakness"],
            "failure_tags": ";".join(p["failure_tags"]), "source": p["source"],
        })
    return buf.getvalue()


@router.get("/runs/{run_id}/promos")
def list_promos(run_id: int, format: str = Query("json", pattern="^(json|csv)$"), db: Session = Depends(get_db)):
    run = _run_or_404(db, run_id)
    promos = [promo_out(p) for p in db.scalars(select(Promo).where(Promo.run_id == run_id).order_by(Promo.rank))]
    if format == "csv":
        return Response(promos_csv(promos), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="run_{run_id}_promos.csv"'})
    return {"run_id": run_id, "status": run.status, "count": len(promos), "promos": promos}


@router.get("/runs/{run_id}/candidates")
def list_candidates(run_id: int, status: str | None = None, db: Session = Depends(get_db)):
    _run_or_404(db, run_id)
    q = select(Candidate).where(Candidate.run_id == run_id).order_by(Candidate.episode, Candidate.id)
    if status:
        q = q.where(Candidate.status == status)
    cands = [candidate_out(c) for c in db.scalars(q)]
    return {"run_id": run_id, "count": len(cands), "candidates": cands}


@router.get("/promos/{promo_id}")
def get_promo(promo_id: int, db: Session = Depends(get_db)):
    p = db.get(Promo, promo_id)
    if not p:
        raise HTTPException(404, "promo not found")
    out = promo_out(p)
    run = db.get(Run, p.run_id)
    eps = sorted({s["episode"] for s in p.candidate.segments_json})
    show = load_show(db, run.show_id, eps)
    out["transcript"] = [
        {"episode": s["episode"],
         "lines": [render_event(e) for e in show[s["episode"]].events_between(s["start_s"], s["end_s"], True)]}
        for s in p.candidate.segments_json]
    return out
