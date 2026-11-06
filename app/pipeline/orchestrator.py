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
from app.llm.client import LLMClient, LLMError
from app.pipeline import validator
from app.pipeline.bible import get_or_build_bible, render_bible
from app.pipeline.common import EpisodeData, load_show
from app.pipeline.judge import heuristic_judgment, judge_episode
from app.pipeline.proposer import propose_episode
from app.pipeline.ranker import Scored, rank, rank_reasons
from app.pipeline.rules import rule_windows

log = logging.getLogger(__name__)

STAGES = ["bible", "propose", "rules", "validate", "judge", "rank"]
TASKS = ["show_bible", "proposer", "judge", "rank_reason"]


def resolve_config(body: dict | None, settings: Settings, llm_available: bool) -> dict:
    body = body or {}
    weights = {"hook": settings.weight_hook, "cliffhanger": settings.weight_cliffhanger,
               "standalone": settings.weight_standalone, **(body.get("weights") or {})}
    versions = {t: settings.default_prompt_version for t in TASKS}
    versions.update(body.get("prompt_versions") or {})
    use_llm = bool(body.get("use_llm", settings.use_llm))
    notes = []
    if use_llm and not llm_available:
        use_llm = False
        notes.append("use_llm requested but no GEMINI_API_KEY is set; running rule-only")
    return {
        "use_llm": use_llm,
        "use_bible": bool(body.get("use_bible", True)),
        "weights": weights,
        "top_n": int(body.get("top_n", settings.top_n)),
        "max_per_episode": int(body.get("max_per_episode", settings.max_per_episode)),
        "rule_windows_per_episode": int(body.get("rule_windows_per_episode", settings.rule_windows_per_episode)),
        "episodes": body.get("episodes"),  # optional subset of episode numbers
        "prompt_versions": versions,
        "notes": notes,
    }


class _Ctx:
    def __init__(self, db: Session, run: Run, show: dict[int, EpisodeData], client: LLMClient | None,
                 settings: Settings):
        self.db, self.run, self.show, self.client, self.settings = db, run, show, client, settings
        self.cfg = run.config_json
        self._bible_text: str | None = None

    def version(self, task: str) -> str:
        return self.cfg["prompt_versions"][task]

    def bible_text(self) -> str:
        if self._bible_text is None:
            self._bible_text = ""
            if self.client and self.cfg.get("use_bible", True):
                try:
                    self._bible_text = render_bible(get_or_build_bible(
                        self.db, self.client, self.run.show_id, self.version("show_bible"), self.run.id))
                except LLMError as e:
                    self.note(f"show bible failed, continuing without it: {e}")
        return self._bible_text

    def progress(self, stage: str, value) -> None:
        self.run.progress = {**(self.run.progress or {}), stage: value}
        self.db.commit()

    def note(self, msg: str) -> None:
        notes = list((self.run.progress or {}).get("notes", []))
        notes.append(msg)
        self.progress("notes", notes)


# --- stages ------------------------------------------------------------------------------------

def stage_bible(ctx: _Ctx) -> None:
    if ctx.client is None or not ctx.cfg.get("use_bible", True):
        ctx.progress("bible", "skipped")
        return
    ctx.progress("bible", "running")
    ctx.bible_text()
    ctx.progress("bible", "done")


def stage_propose(ctx: _Ctx) -> None:
    ctx.db.execute(delete(Candidate).where(Candidate.run_id == ctx.run.id, Candidate.source == "llm"))
    ctx.db.commit()
    if ctx.client is None:
        ctx.progress("propose", "skipped")
        return
    bible = ctx.bible_text()
    n, failed = len(ctx.show), 0
    ctx.progress("propose", f"0/{n}")
    for i, ep in enumerate(ctx.show.values(), start=1):
        try:
            props = propose_episode(ctx.client, ep, bible, ctx.version("proposer"), min_s=ctx.settings.min_clip_s,
                                    max_s=ctx.settings.max_clip_s,
                                    max_proposals=ctx.settings.max_proposals_per_episode, run_id=ctx.run.id)
        except LLMError as e:
            failed += 1
            ctx.note(f"proposer failed for episode {ep.number}: {e}")
            props = []
        for p in props:
            ctx.db.add(Candidate(run_id=ctx.run.id, source="llm", episode=ep.number, segments_json=p["segments"],
                                 meta_json={**p["meta"], "proposed_segments": p["segments"]}))
        ctx.db.commit()
        ctx.progress("propose", f"{i}/{n}" + (f" ({failed} failed)" if failed else ""))


def stage_rules(ctx: _Ctx) -> None:
    ctx.db.execute(delete(Candidate).where(Candidate.run_id == ctx.run.id, Candidate.source == "rule"))
    k = ctx.cfg.get("rule_windows_per_episode", ctx.settings.rule_windows_per_episode)
    if ctx.client is None:
        k = max(k, 3)  # rule-only: generate a few more so the top list fills up
    for ep in ctx.show.values():
        for w in rule_windows(ep, ctx.settings.min_clip_s, ctx.settings.max_clip_s, k):
            ctx.db.add(Candidate(run_id=ctx.run.id, source="rule", episode=ep.number, segments_json=w["segments"],
                                 meta_json={**w["meta"], "proposed_segments": w["segments"]}))
    ctx.db.commit()
    ctx.progress("rules", "done")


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
    # Near-duplicates: LLM proposals win over rule windows; within a source, earlier/better first.
    valid = [c for c in cands if c.status == "valid"]
    valid.sort(key=lambda c: (c.source != "llm", -(c.meta_json.get("rule_score") or 0), c.id))
    for dropped, kept in validator.dedupe([(c.id, c.segments_json) for c in valid]).items():
        c = next(x for x in valid if x.id == dropped)
        c.status, c.reject_reason = "rejected", f"duplicate of candidate {kept}"
    ctx.db.commit()
    counts = {"valid": sum(c.status == "valid" for c in cands), "rejected": sum(c.status == "rejected" for c in cands)}
    ctx.progress("validate", counts)


def stage_judge(ctx: _Ctx) -> None:
    cand_ids = select(Candidate.id).where(Candidate.run_id == ctx.run.id)
    ctx.db.execute(delete(Judgment).where(Judgment.candidate_id.in_(cand_ids)))
    ctx.db.commit()
    valid = ctx.db.scalars(select(Candidate).where(Candidate.run_id == ctx.run.id, Candidate.status == "valid")
                           .order_by(Candidate.episode, Candidate.id)).all()
    by_ep: dict[int, list[Candidate]] = {}
    for c in valid:
        by_ep.setdefault(c.episode, []).append(c)
    bible = ctx.bible_text() if ctx.client else ""
    for i, (epno, cs) in enumerate(by_ep.items(), start=1):
        results: dict[int, dict] = {}
        if ctx.client is not None:
            try:
                results = judge_episode(ctx.client, epno, [(c.id, c.segments_json, c.duration_s) for c in cs],
                                        ctx.show, bible, ctx.version("judge"), run_id=ctx.run.id)
            except LLMError as e:
                ctx.note(f"judge failed for episode {epno}, heuristic scores used: {e}")
        for c in cs:
            j = results.get(c.id)
            if j is None:
                j = heuristic_judgment(c.segments_json, ctx.show)
                j["judged_by"] = "heuristic" if ctx.client is None else "heuristic_fallback"
            ctx.db.add(Judgment(candidate_id=c.id, **j))
        ctx.db.commit()
        ctx.progress("judge", f"{i}/{len(by_ep)}")
    if not by_ep:
        ctx.progress("judge", "no valid clips")


def stage_rank(ctx: _Ctx) -> None:
    ctx.db.execute(delete(Promo).where(Promo.run_id == ctx.run.id))
    ctx.db.commit()  # never hold a write transaction open across an LLM call
    rows = ctx.db.execute(select(Candidate, Judgment).join(Judgment, Judgment.candidate_id == Candidate.id)
                          .where(Candidate.run_id == ctx.run.id, Candidate.status == "valid")).all()
    items = [Scored(candidate_id=c.id, episode=c.episode, segments=c.segments_json, duration_s=c.duration_s,
                    hook_s=j.hook_s, cliff_s=j.cliff_s, stand_s=j.stand_s, hook=j.hook,
                    cliffhanger=j.cliffhanger, why=j.why) for c, j in rows]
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
    "bible": stage_bible, "propose": stage_propose, "rules": stage_rules,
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
            client = client_factory() if run.config_json.get("use_llm") else None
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
