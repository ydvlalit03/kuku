"""Runs the pipeline stages in order, saving each stage's results before the next starts.

run.stage holds the last finished stage, so a resumed run continues after it. Every stage first
deletes its own partial output, which makes it safe to re-run; the LLM cache makes repeats free.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.db.models import Candidate, Judgment, Promo, Run
from app.llm.client import LLMClient, LLMError, QuotaExhausted
from app.pipeline import validator
from app.pipeline.bible import get_or_build_bible, render_bible
from app.pipeline.common import EpisodeData, load_show
from app.pipeline.highlights import choose_boundaries, detect_highlights, rulebook
from app.pipeline.judge import judge_episode
from app.pipeline.ranker import Scored, rank, rank_reasons
from app.pipeline.signals import MAX_TOTAL, signal_bonus

log = logging.getLogger(__name__)

STAGES = ["bible", "highlights", "boundaries", "validate", "judge", "rank"]
DEFAULT_VERSIONS = {"show_bible": "v2", "highlights": "v1", "boundaries": "v1", "judge": "v2", "rank_reason": "v1"}
TASKS = list(DEFAULT_VERSIONS)


class LLMRequired(ValueError):
    """Candidates come only from the LLM, so a run needs a configured model."""


def resolve_config(body: dict | None, settings: Settings, llm_available: bool) -> dict:
    body = body or {}
    if not llm_available:
        raise LLMRequired("no LLM configured: set GEMINI_API_KEYS, or LLM_PROVIDER=huggingface + HF_TOKEN, "
                          "or LLM_PROVIDER=openai + OPENAI_BASE_URL/OPENAI_API_KEY/OPENAI_MODELS")
    weights = {"hook": settings.weight_hook, "cliffhanger": settings.weight_cliffhanger,
               "standalone": settings.weight_standalone, **(body.get("weights") or {})}
    versions = {**DEFAULT_VERSIONS, **(body.get("prompt_versions") or {})}
    return {
        "use_llm": True,
        "use_bible": bool(body.get("use_bible", True)),
        "weights": weights,
        "signal_bonus_max": float(body.get("signal_bonus_max", settings.signal_bonus_max)),
        "top_n": int(body.get("top_n", settings.top_n)),
        "max_per_episode": int(body.get("max_per_episode", settings.max_per_episode)),
        "episodes": body.get("episodes"),  # optional subset of episode numbers
        "prompt_versions": versions,
        "notes": [],
    }


class _Ctx:
    def __init__(self, db: Session, run: Run, show: dict[int, EpisodeData], client: LLMClient,
                 settings: Settings):
        self.db, self.run, self.show, self.client, self.settings = db, run, show, client, settings
        self.cfg = run.config_json
        self._bible_text: str | None = None
        self._bible: dict | None = None

    def version(self, task: str) -> str:
        return self.cfg["prompt_versions"][task]

    def bible_text(self) -> str:
        if self._bible_text is None:
            self._bible_text = ""
            if self.cfg.get("use_bible", True):
                try:
                    self._bible = get_or_build_bible(self.db, self.client, self.run.show_id,
                                                     self.version("show_bible"), self.run.id)
                    self._bible_text = render_bible(self._bible)
                except QuotaExhausted:
                    raise
                except LLMError as e:
                    self.note(f"show bible failed, continuing without it: {e}")
        return self._bible_text

    def rulebook(self) -> tuple[str, str]:
        self.bible_text()
        return rulebook((self._bible or {}).get("audience"))

    def progress(self, stage: str, value) -> None:
        self.run.progress = {**(self.run.progress or {}), stage: value}
        self.db.commit()

    def note(self, msg: str) -> None:
        notes = list((self.run.progress or {}).get("notes", []))
        notes.append(msg)
        self.progress("notes", notes)


# --- stages ------------------------------------------------------------------------------------

def stage_bible(ctx: _Ctx) -> None:
    if not ctx.cfg.get("use_bible", True):
        ctx.progress("bible", "skipped")
        return
    ctx.progress("bible", "running")
    ctx.bible_text()
    audience, _ = ctx.rulebook()
    ctx.progress("bible", f"done · {audience} rulebook")


def stage_highlights(ctx: _Ctx) -> None:
    """One LLM call per episode; highlights are kept in progress['highlights_by_ep'] for the next stage."""
    bible = ctx.bible_text()
    _, rules_text = ctx.rulebook()
    n, failed, found = len(ctx.show), 0, {}
    ctx.progress("highlights", f"0/{n}")
    for i, ep in enumerate(ctx.show.values(), start=1):
        try:
            found[str(ep.number)] = detect_highlights(
                ctx.client, ep, bible, rules_text, ctx.version("highlights"),
                max_moments=ctx.settings.max_highlights_per_episode,
                max_core_s=ctx.settings.max_highlight_core_s, run_id=ctx.run.id)
        except QuotaExhausted:
            raise
        except LLMError as e:
            failed += 1
            ctx.note(f"highlights failed for episode {ep.number}: {e}")
            found[str(ep.number)] = []
        ctx.run.progress = {**(ctx.run.progress or {}), "highlights_by_ep": found}
        ctx.progress("highlights", f"{i}/{n}" + (f" ({failed} failed)" if failed else ""))


def stage_boundaries(ctx: _Ctx) -> None:
    ctx.db.execute(delete(Candidate).where(Candidate.run_id == ctx.run.id))
    ctx.db.commit()
    bible = ctx.bible_text()
    found = (ctx.run.progress or {}).get("highlights_by_ep", {})
    k = ctx.settings.highlights_for_boundaries
    n, failed, made = len(ctx.show), 0, 0
    ctx.progress("boundaries", f"0/{n}")
    for i, ep in enumerate(ctx.show.values(), start=1):
        hls = found.get(str(ep.number), [])[:k]
        props = []
        if hls:
            try:
                props = choose_boundaries(ctx.client, ep, hls, bible, ctx.version("boundaries"),
                                          min_s=ctx.settings.min_clip_s, max_s=ctx.settings.max_clip_s,
                                          run_id=ctx.run.id)
            except QuotaExhausted:
                raise
            except LLMError as e:
                failed += 1
                ctx.note(f"boundaries failed for episode {ep.number}: {e}")
        for p in props:
            ctx.db.add(Candidate(run_id=ctx.run.id, source="llm", episode=ep.number, segments_json=p["segments"],
                                 meta_json={**p["meta"], "proposed_segments": p["segments"]}))
        made += len(props)
        ctx.db.commit()
        ctx.progress("boundaries", f"{i}/{n} · {made} clips" + (f" ({failed} failed)" if failed else ""))


def stage_validate(ctx: _Ctx) -> None:
    s = ctx.settings
    cands = ctx.db.scalars(select(Candidate).where(Candidate.run_id == ctx.run.id).order_by(Candidate.id)).all()
    for c in cands:
        r = validator.validate_candidate(c.meta_json.get("proposed_segments", c.segments_json), ctx.show,
                                         s.min_clip_s, s.max_clip_s, s.end_pad_s)
        c.segments_json = r.segments
        c.duration_s = r.duration_s
        c.status = "valid" if r.ok else "rejected"
        c.reject_reason = r.reason
    # Near-duplicates: the clip built on the stronger highlight wins.
    valid = [c for c in cands if c.status == "valid"]
    valid.sort(key=lambda c: (-((c.meta_json.get("highlight") or {}).get("points") or 0), c.id))
    for dropped, kept in validator.dedupe([(c.id, c.segments_json) for c in valid]).items():
        c = next(x for x in valid if x.id == dropped)
        c.status, c.reject_reason = "rejected", f"duplicate of candidate {kept}"
    ctx.db.commit()
    counts = {"valid": sum(c.status == "valid" for c in cands), "rejected": sum(c.status == "rejected" for c in cands)}
    ctx.progress("validate", counts)


def stage_judge(ctx: _Ctx) -> None:
    notes = [n for n in (ctx.run.progress or {}).get("notes", []) if not n.startswith("judge failed")]
    ctx.progress("notes", notes)  # a resumed judge stage starts clean
    cand_ids = select(Candidate.id).where(Candidate.run_id == ctx.run.id)
    ctx.db.execute(delete(Judgment).where(Judgment.candidate_id.in_(cand_ids)))
    ctx.db.commit()
    valid = ctx.db.scalars(select(Candidate).where(Candidate.run_id == ctx.run.id, Candidate.status == "valid")
                           .order_by(Candidate.episode, Candidate.id)).all()
    by_ep: dict[int, list[Candidate]] = {}
    for c in valid:
        by_ep.setdefault(c.episode, []).append(c)
    bible = ctx.bible_text()
    scale = ctx.cfg.get("signal_bonus_max", ctx.settings.signal_bonus_max) / MAX_TOTAL
    unjudged = 0
    for i, (epno, cs) in enumerate(by_ep.items(), start=1):
        results: dict[int, dict] = {}
        try:
            results = judge_episode(ctx.client, epno, [(c.id, c.segments_json, c.duration_s) for c in cs],
                                    ctx.show, bible, ctx.version("judge"), run_id=ctx.run.id)
        except QuotaExhausted:
            raise
        except LLMError as e:
            ctx.note(f"judge failed for episode {epno}; its clips stay unjudged and unranked: {e}")
        for c in cs:
            j = results.get(c.id)
            if j is None:
                unjudged += 1
                continue
            j["detail_json"]["signals"] = signal_bonus(c.segments_json, ctx.show, scale)
            ctx.db.add(Judgment(candidate_id=c.id, **j))
        ctx.db.commit()
        ctx.progress("judge", f"{i}/{len(by_ep)}" + (f" ({unjudged} unjudged)" if unjudged else ""))
    if not by_ep:
        ctx.progress("judge", "no valid clips")


def stage_rank(ctx: _Ctx) -> None:
    ctx.db.execute(delete(Promo).where(Promo.run_id == ctx.run.id))
    ctx.db.commit()  # never hold a write transaction open across an LLM call
    rows = ctx.db.execute(select(Candidate, Judgment).join(Judgment, Judgment.candidate_id == Candidate.id)
                          .where(Candidate.run_id == ctx.run.id, Candidate.status == "valid")).all()
    items = [Scored(candidate_id=c.id, episode=c.episode, segments=c.segments_json, duration_s=c.duration_s,
                    hook_s=j.hook_s, cliff_s=j.cliff_s, stand_s=j.stand_s, hook=j.hook,
                    cliffhanger=j.cliffhanger, why=j.why,
                    bonus=((j.detail_json or {}).get("signals") or {}).get("bonus", 0.0)) for c, j in rows]
    ranked = rank(items, ctx.cfg["weights"], ctx.cfg["top_n"], ctx.cfg["max_per_episode"])
    try:
        reasons = rank_reasons(ctx.client, ranked, ctx.settings.rank_reason_top, ctx.version("rank_reason"),
                               run_id=ctx.run.id)
    except LLMError as e:
        ctx.note(f"rank reasons failed, template reasons used: {e}")
        reasons = rank_reasons(None, ranked, 0, ctx.version("rank_reason"))
    for i, it in enumerate(ranked, start=1):
        ctx.db.add(Promo(run_id=ctx.run.id, candidate_id=it.candidate_id, rank=i, final_score=it.final,
                         rank_reason=reasons[i]))
    ctx.db.commit()
    ctx.progress("rank", f"{len(ranked)} promos")


STAGE_FNS: dict[str, Callable[[_Ctx], None]] = {
    "bible": stage_bible, "highlights": stage_highlights, "boundaries": stage_boundaries,
    "validate": stage_validate, "judge": stage_judge, "rank": stage_rank,
}


def run_pipeline(run_id: int, session_factory: sessionmaker[Session],
                 client_factory: Callable[[], LLMClient | None], settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    with session_factory() as db:
        run = db.get(Run, run_id)
        if run is None:
            raise ValueError(f"run {run_id} not found")
        start = STAGES.index(run.stage) + 1 if run.stage in STAGES else 0
        run.status, run.error, run.finished_at = "running", None, None
        run.started_at = run.started_at or datetime.now(timezone.utc)
        db.commit()
        try:
            show = load_show(db, run.show_id, run.config_json.get("episodes"))
            client = client_factory()
            if client is None:
                raise LLMRequired("no LLM configured for this server")
            ctx = _Ctx(db, run, show, client, settings)
            for stage in STAGES[start:]:
                STAGE_FNS[stage](ctx)
                run.stage = stage
                db.commit()
            run.status = "done"
        except Exception as e:  # keep the run record; resume continues after run.stage
            log.exception("run %s failed", run_id)
            db.rollback()
            run = db.get(Run, run_id)
            run.status, run.error = "failed", f"{type(e).__name__}: {e}"
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
