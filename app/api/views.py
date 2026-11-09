"""Server-rendered pages (Jinja2). Pages only read; admin actions call the JSON API from the browser
with the admin token kept in localStorage.

  /                       shows dashboard (latest finished run's top promos up front for reviewers)
  /shows/{id}/view        one show: episodes and its runs
  /r/{id}                 run overview: pipeline, stats, model used, LLM usage, top promos
  /r/{id}/promos          every ranked promo + where it sits in the show
  /r/{id}/p/{rank}        one promo for review: transcript, per-parameter evidence, reasons
  /r/{id}/candidates      every candidate and why rejected ones were dropped
  /new                    upload episodes and run
  /settings               model provider, models and API keys
  /about                  how it works
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.serializers import promo_out
from app.config import get_settings
from app.db.models import Candidate, Episode, Event, LLMCall, Promo, Run, Show
from app.db.session import get_db
from app.llm.registry import effective_config
from app.pipeline.common import load_show
from app.pipeline.parser import fmt_ts
from app.pipeline.ranker import final_score

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[1] / "templates"))
templates.env.filters["ts"] = fmt_ts

HOOK_WINDOW_S = 3.0
CLIFF_WINDOW_S = 4.0
STAGES = [("bible", "Show bible", "who is who · picks the rulebook"),
          ("highlights", "Highlights", "LLM finds the key beats"),
          ("boundaries", "Open & cut", "LLM picks start and end"),
          ("validate", "Validate", "20–60 s, clean cuts, no dupes"),
          ("judge", "Judge", "evidence · reasoning · confidence"),
          ("rank", "Rank", "best clips, ≤3 per episode")]


def _page(request: Request, name: str, ctx: dict, nav: str = "") -> HTMLResponse:
    return templates.TemplateResponse(request, name, {"nav": nav, **ctx})


def _llm_label(cfg: dict | None) -> str:
    if not cfg:
        return "—"
    models = cfg.get("models") or []
    return f"{cfg.get('label') or cfg.get('kind')} · {models[0] if models else '?'}"


def _run_llm(run: Run) -> str:
    cfg = run.config_json or {}
    if cfg.get("llm"):
        return _llm_label(cfg["llm"])
    return "Gemini (env)" if cfg.get("use_llm") else "Rule-only (v1)"


# --- shared run data ----------------------------------------------------------------------------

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


def _card(p: Promo) -> dict:
    d = promo_out(p)
    j = p.candidate.judgment
    d["judged_by"] = j.judged_by if j else ""
    d["detail"] = (j.detail_json if j else None) or {}
    d["signals"] = d["detail"].get("signals")
    meta = p.candidate.meta_json or {}
    d["highlight"] = meta.get("highlight")
    d["boundary"] = ({k: meta.get(k) for k in ("opening_reason", "ending_reason", "ending_adjusted")}
                     if meta.get("opening_reason") else None)
    d["episodes"] = sorted({s["episode"] for s in d["segments"]})
    return d


def _header(db: Session, run: Run) -> dict:
    show = db.get(Show, run.show_id)
    cand_counts = dict(db.execute(select(Candidate.status, func.count(Candidate.id))
                                  .where(Candidate.run_id == run.id).group_by(Candidate.status)).all())
    n_promos = db.scalar(select(func.count(Promo.id)).where(Promo.run_id == run.id))
    calls = dict(db.execute(select(LLMCall.status, func.count(LLMCall.id)).where(LLMCall.run_id == run.id)
                            .group_by(LLMCall.status)).all())
    progress = run.progress or {}
    return {
        "run": run, "show": show, "llm_label": _run_llm(run),
        "active": run.status in ("queued", "running"),
        "n_eps": len(run.config_json.get("episodes") or []) or
                 db.scalar(select(func.count(Episode.id)).where(Episode.show_id == show.id)),
        "cand": {"total": sum(cand_counts.values()), "valid": cand_counts.get("valid", 0),
                 "rejected": cand_counts.get("rejected", 0)},
        "n_promos": n_promos,
        "calls": {"real": calls.get("ok", 0), "cache": calls.get("cache_hit", 0),
                  "failed": sum(v for k, v in calls.items() if k not in ("ok", "cache_hit"))},
        "notes": progress.get("notes", []),
        "stages": [{"key": k, "label": lab, "help": h, "value": progress.get(k)} for k, lab, h in STAGES],
        "pipe_state": {"status": run.status, "progress": {k: v for k, v in progress.items() if k != "highlights_by_ep"},
                       "last_finished_stage": run.stage,
                       "started_at": run.started_at.isoformat() if run.started_at else None},
        "runs_of_show": db.scalars(select(Run).where(Run.show_id == show.id).order_by(Run.id.desc())).all(),
    }


def _cards(db: Session, run: Run, limit: int | None = None) -> list[dict]:
    q = select(Promo).where(Promo.run_id == run.id).order_by(Promo.rank)
    if limit:
        q = q.limit(limit)
    return [_card(p) for p in db.scalars(q).all()]


def _get_run(db: Session, run_id: int) -> Run:
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run


# --- pages ----------------------------------------------------------------------------------------

@router.get("/", response_class=HTMLResponse)
def home(request: Request, db: Session = Depends(get_db)):
    shows = []
    for s in db.scalars(select(Show).order_by(Show.id.desc())).all():
        runs = db.scalars(select(Run).where(Run.show_id == s.id).order_by(Run.id.desc())).all()
        latest_done = next((r for r in runs if r.status == "done"), None)
        shows.append({
            "show": s, "n_eps": db.scalar(select(func.count(Episode.id)).where(Episode.show_id == s.id)),
            "runs": len(runs), "latest": runs[0] if runs else None, "latest_done": latest_done,
            "promos": db.scalar(select(func.count(Promo.id)).where(Promo.run_id == latest_done.id)) if latest_done else 0,
        })
    featured = db.scalar(select(Run).where(Run.status == "done").order_by(Run.finished_at.desc(), Run.id.desc()))
    ctx = {"shows": shows, "featured": featured, "featured_cards": _cards(db, featured, 3) if featured else [],
           "featured_show": db.get(Show, featured.show_id) if featured else None,
           "featured_llm": _run_llm(featured) if featured else ""}
    return _page(request, "home.html", ctx, "shows")


@router.get("/shows/{show_id}/view", response_class=HTMLResponse)
def show_page(show_id: int, request: Request, db: Session = Depends(get_db)):
    show = db.get(Show, show_id)
    if not show:
        raise HTTPException(404, "show not found")
    eps = db.scalars(select(Episode).where(Episode.show_id == show.id).order_by(Episode.number)).all()
    ev_counts = dict(db.execute(select(Event.episode_id, func.count(Event.id)).join(Episode)
                                .where(Episode.show_id == show.id).group_by(Event.episode_id)).all())
    runs = []
    for r in db.scalars(select(Run).where(Run.show_id == show.id).order_by(Run.id.desc())).all():
        runs.append({"run": r, "llm": _run_llm(r),
                     "promos": db.scalar(select(func.count(Promo.id)).where(Promo.run_id == r.id)),
                     "cands": db.scalar(select(func.count(Candidate.id)).where(Candidate.run_id == r.id)),
                     "eps": r.config_json.get("episodes")})
    ctx = {"show": show, "episodes": [{"ep": e, "events": ev_counts.get(e.id, 0)} for e in eps], "runs": runs,
           "total_min": round(sum(e.duration_s for e in eps) / 60, 1)}
    return _page(request, "show.html", ctx, "shows")


@router.get("/r/{run_id}", response_class=HTMLResponse)
def run_overview(run_id: int, request: Request, db: Session = Depends(get_db)):
    run = _get_run(db, run_id)
    usage = []
    for task, status, n, tin, tout, ms in db.execute(
            select(LLMCall.task, LLMCall.status, func.count(LLMCall.id), func.sum(LLMCall.tokens_in),
                   func.sum(LLMCall.tokens_out), func.avg(LLMCall.latency_ms))
            .where(LLMCall.run_id == run.id).group_by(LLMCall.task, LLMCall.status)).all():
        usage.append({"task": task, "status": status, "n": n, "tin": tin or 0, "tout": tout or 0,
                      "ms": int(ms or 0)})
    usage.sort(key=lambda u: ([s for s, *_ in STAGES].index(u["task"]) if u["task"] in [s for s, *_ in STAGES]
                              else 9, u["task"], u["status"]))
    models = dict(db.execute(select(LLMCall.model, func.count(LLMCall.id))
                             .where(LLMCall.run_id == run.id, LLMCall.status == "ok", LLMCall.model.is_not(None))
                             .group_by(LLMCall.model)).all())
    ctx = {**_header(db, run), "tab": "overview", "top": _cards(db, run, 5), "usage": usage, "models_used": models,
           "tokens": {"in": sum(u["tin"] for u in usage), "out": sum(u["tout"] for u in usage)}}
    return _page(request, "run_overview.html", ctx, "shows")


@router.get("/r/{run_id}/promos", response_class=HTMLResponse)
def run_promos(run_id: int, request: Request, db: Session = Depends(get_db)):
    run = _get_run(db, run_id)
    cards = _cards(db, run)
    durations = dict(db.execute(select(Episode.number, Episode.duration_s).where(Episode.show_id == run.show_id)).all())
    wanted = run.config_json.get("episodes")
    spans: dict[int, list] = {n: [] for n in sorted(durations) if not wanted or n in wanted}
    for d in cards:
        for s in d["segments"]:
            dur = durations.get(s["episode"]) or 1
            spans.setdefault(s["episode"], []).append({
                "rank": d["rank"], "left": round(100 * s["start_s"] / dur, 2),
                "width": max(round(100 * (s["end_s"] - s["start_s"]) / dur, 2), 0.8)})
    ep_map = [{"number": n, "duration": durations.get(n, 0), "spans": sp} for n, sp in spans.items()]
    return _page(request, "run_promos.html", {**_header(db, run), "tab": "promos", "promos": cards,
                                              "ep_map": ep_map}, "shows")


@router.get("/r/{run_id}/p/{rank}", response_class=HTMLResponse)
def promo_page(run_id: int, rank: int, request: Request, db: Session = Depends(get_db)):
    run = _get_run(db, run_id)
    p = db.scalar(select(Promo).where(Promo.run_id == run.id, Promo.rank == rank))
    if not p:
        raise HTTPException(404, "promo not found")
    d = _card(p)
    loaded = load_show(db, run.show_id, d["episodes"])
    d["transcript"] = _transcript(p.candidate.segments_json, loaded)
    total = db.scalar(select(func.count(Promo.id)).where(Promo.run_id == run.id))
    return _page(request, "promo.html", {**_header(db, run), "tab": "promos", "p": d, "total": total,
                                         "prev": rank - 1 if rank > 1 else None,
                                         "next": rank + 1 if rank < total else None}, "shows")


@router.get("/r/{run_id}/candidates", response_class=HTMLResponse)
def run_candidates(run_id: int, request: Request, db: Session = Depends(get_db)):
    run = _get_run(db, run_id)
    promo_rank = dict(db.execute(select(Promo.candidate_id, Promo.rank).where(Promo.run_id == run.id)).all())
    w = run.config_json.get("weights", {})
    weights = {"hook": w.get("hook", .4), "cliffhanger": w.get("cliffhanger", .4), "standalone": w.get("standalone", .2)}
    rows = []
    for c in db.scalars(select(Candidate).where(Candidate.run_id == run.id).order_by(Candidate.episode, Candidate.id)):
        j, meta = c.judgment, c.meta_json or {}
        h = meta.get("highlight") or {}
        seg = c.segments_json[0] if c.segments_json else {}
        rows.append({
            "id": c.id, "episode": c.episode, "status": c.status, "reason": c.reject_reason or "",
            "duration": c.duration_s, "rank": promo_rank.get(c.id),
            "span": (f"{fmt_ts(seg['start_s'])}–{fmt_ts(seg['end_s'])}" if "start_s" in seg else
                     f"{seg.get('start_event_id', '?')}–{seg.get('end_event_id', '?')}"),
            "rule": (h.get("rule") or c.source).replace("_", " "), "points": h.get("points"),
            "moment": h.get("reason") or meta.get("hook_note", ""),
            "scores": (j.hook_s, j.cliff_s, j.stand_s) if j else None,
            "final": final_score(j.hook_s, j.cliff_s, j.stand_s, weights,
                                 ((j.detail_json or {}).get("signals") or {}).get("bonus", 0.0)) if j else None,
            "tags": j.failure_tags if j else [],
        })
    return _page(request, "run_candidates.html", {**_header(db, run), "tab": "candidates", "rows": rows,
                                                  "episodes": sorted({r["episode"] for r in rows})}, "shows")


@router.get("/runs/{run_id}/view")
def run_view_redirect(run_id: int):
    return RedirectResponse(f"/r/{run_id}", status_code=307)


@router.get("/new", response_class=HTMLResponse)
def new_run(request: Request, db: Session = Depends(get_db)):
    shows = []
    for s in db.scalars(select(Show).order_by(Show.id.desc()).limit(20)).all():
        latest = db.scalar(select(Run.id).where(Run.show_id == s.id).order_by(Run.id.desc()))
        nums = list(db.scalars(select(Episode.number).where(Episode.show_id == s.id).order_by(Episode.number)))
        shows.append({"id": s.id, "name": s.name, "latest": latest, "episodes": nums})
    cfg = effective_config(db)
    return _page(request, "upload.html", {
        "shows": shows, "preselect": request.query_params.get("show", ""),
        "llm_available": bool(cfg and cfg.ready()), "llm_label": _llm_label(cfg.public()) if cfg else "",
        "top_n": get_settings().top_n}, "new")


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request):
    return _page(request, "settings.html", {}, "settings")


@router.get("/about", response_class=HTMLResponse)
def about_page(request: Request):
    s = get_settings()
    return _page(request, "about.html", {"s": s}, "about")
