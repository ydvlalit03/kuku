"""Server-rendered results pages (Jinja2). Read-only; admin actions call the JSON API from the browser."""
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.serializers import promo_out
from app.config import get_settings
from app.db.models import Candidate, Episode, Event, LLMCall, Promo, Run, Show
from app.db.session import get_db
from app.pipeline.common import load_show
from app.pipeline.parser import fmt_ts
from app.pipeline.ranker import final_score

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))
templates.env.filters["ts"] = fmt_ts

def llm_ok() -> bool:
    s = get_settings()
    return s.llm_provider == "fake" or bool(s.api_keys)


HOOK_WINDOW_S = 3.0
CLIFF_WINDOW_S = 4.0


def _transcript(segments: list[dict], show) -> list[dict]:
    out = []
    for s in segments:
        lines = []
        for e in show[s["episode"]].events_between(s["start_s"], s["end_s"], include_camera=True):
            lines.append({
                "t": fmt_ts(e.start_s), "rel": round(e.start_s - s["start_s"], 1), "kind": e.kind,
                "speaker": e.speaker, "emotion": e.emotion, "text": e.text, "id": e.event_id,
                "zone": "hook" if e.start_s < s["start_s"] + HOOK_WINDOW_S else
                        "cliff" if e.end_s > s["end_s"] - CLIFF_WINDOW_S else "",
            })
        out.append({"episode": s["episode"], "start": fmt_ts(s["start_s"]), "end": fmt_ts(s["end_s"]),
                    "lines": lines})
    return out


def _run_context(db: Session, run: Run) -> dict:
    show = db.get(Show, run.show_id)
    n_eps = db.scalar(select(func.count(Episode.id)).where(Episode.show_id == show.id))
    n_events = db.scalar(select(func.count(Event.id)).join(Episode).where(Episode.show_id == show.id))
    promos = db.scalars(select(Promo).where(Promo.run_id == run.id).order_by(Promo.rank)).all()
    eps_needed = sorted({s["episode"] for p in promos for s in p.candidate.segments_json})
    loaded = load_show(db, show.id, eps_needed) if eps_needed else {}
    cards = []
    for p in promos:
        d = promo_out(p)
        d["transcript"] = _transcript(p.candidate.segments_json, loaded)
        j = p.candidate.judgment
        d["judged_by"] = j.judged_by if j else ""
        d["detail"] = (j.detail_json if j else None) or {}
        d["signals"] = d["detail"].get("signals")
        meta = p.candidate.meta_json or {}
        d["highlight"] = meta.get("highlight")
        d["boundary"] = {k: meta.get(k) for k in ("opening_reason", "ending_reason", "ending_adjusted")} \
            if meta.get("opening_reason") else None
        cards.append(d)

    cands = db.scalars(select(Candidate).where(Candidate.run_id == run.id)
                       .order_by(Candidate.episode, Candidate.id)).all()
    promoted = {p.candidate_id for p in promos}
    cand_rows = []
    for c in cands:
        j = c.judgment
        final = None
        if j:
            w = run.config_json.get("weights", {})
            final = final_score(j.hook_s, j.cliff_s, j.stand_s, {"hook": w.get("hook", .4),
                                "cliffhanger": w.get("cliffhanger", .4), "standalone": w.get("standalone", .2)},
                                ((j.detail_json or {}).get("signals") or {}).get("bonus", 0.0))
        seg = c.segments_json[0] if c.segments_json else {}
        cand_rows.append({
            "id": c.id, "episode": c.episode, "source": c.source,
            "highlight": (lambda h: f"{h['rule'].replace('_', ' ')} · {h['points']:g}" if h else c.source)(
                (c.meta_json or {}).get("highlight")), "status": c.status,
            "reason": c.reject_reason or "", "duration": c.duration_s,
            "span": f"{fmt_ts(seg['start_s'])}–{fmt_ts(seg['end_s'])}" if "start_s" in seg else
                    f"{seg.get('start_event_id', '?')}–{seg.get('end_event_id', '?')}",
            "final": final, "promoted": c.id in promoted,
            "hook": j.hook if j else ((c.meta_json or {}).get("highlight") or {}).get("reason", ""),
        })
    calls = dict(db.execute(select(LLMCall.status, func.count(LLMCall.id)).where(LLMCall.run_id == run.id)
                            .group_by(LLMCall.status)).all())
    other_runs = db.scalars(select(Run).where(Run.show_id == show.id).order_by(Run.id.desc())).all()
    # Promo map: where each ranked promo sits inside its episode.
    durations = dict(db.execute(select(Episode.number, Episode.duration_s).where(Episode.show_id == show.id)).all())
    spans: dict[int, list] = {n: [] for n in sorted(durations)}
    for d in cards:
        for s in d["segments"]:
            dur = durations.get(s["episode"]) or 1
            spans.setdefault(s["episode"], []).append({
                "rank": d["rank"], "left": round(100 * s["start_s"] / dur, 2),
                "width": max(round(100 * (s["end_s"] - s["start_s"]) / dur, 2), 0.8)})
    ep_map = [{"number": n, "duration": durations.get(n, 0), "spans": sp} for n, sp in spans.items()]
    return {
        "ep_map": ep_map,
        "run": run, "show": show, "n_eps": n_eps, "n_events": n_events, "promos": cards,
        "candidates": cand_rows,
        "cand_counts": {
            "total": len(cands), "valid": sum(c.status == "valid" for c in cands),
            "rejected": sum(c.status == "rejected" for c in cands),
            "llm": sum(c.source == "llm" for c in cands), "rule": sum(c.source == "rule" for c in cands)},
        "calls": {"real": calls.get("ok", 0), "cache": calls.get("cache_hit", 0),
                  "failed": sum(v for k, v in calls.items() if k not in ("ok", "cache_hit"))},
        "other_runs": other_runs,
        "mode": "LLM" if run.config_json.get("use_llm") else "Rule-only",
        "active": run.status in ("queued", "running"),
        "llm_available": llm_ok(),
    }


@router.get("/", response_class=HTMLResponse)
def index(request: Request, db: Session = Depends(get_db)):
    run = db.scalar(select(Run).where(Run.status == "done").order_by(Run.finished_at.desc(), Run.id.desc()))
    run = run or db.scalar(select(Run).order_by(Run.id.desc()))
    if run:
        return templates.TemplateResponse(request, "run.html", _run_context(db, run))
    shows = db.scalars(select(Show).order_by(Show.id.desc())).all()
    return templates.TemplateResponse(request, "empty.html", {"shows": shows,
                                                              "llm_available": llm_ok()})


@router.get("/new", response_class=HTMLResponse)
def new_run(request: Request, db: Session = Depends(get_db)):
    shows = []
    for s in db.scalars(select(Show).order_by(Show.id.desc()).limit(10)).all():
        latest = db.scalar(select(Run.id).where(Run.show_id == s.id).order_by(Run.id.desc()))
        nums = list(db.scalars(select(Episode.number).where(Episode.show_id == s.id).order_by(Episode.number)))
        shows.append({"id": s.id, "name": s.name, "latest": latest, "episodes": nums})
    return templates.TemplateResponse(request, "upload.html", {
        "shows": shows, "preselect": request.query_params.get("show", ""),
        "llm_available": llm_ok(), "top_n": get_settings().top_n})


@router.get("/runs/{run_id}/view", response_class=HTMLResponse)
def run_view(run_id: int, request: Request, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return templates.TemplateResponse(request, "run.html", _run_context(db, run))
