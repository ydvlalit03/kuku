from app.db.models import Candidate, Judgment, Promo, Run
from app.pipeline.parser import fmt_ts


def segments_out(segs: list[dict]) -> list[dict]:
    out = []
    for s in segs:
        d = {"episode": s["episode"], "start_event_id": s["start_event_id"], "end_event_id": s["end_event_id"]}
        if "start_s" in s:
            d.update(start=fmt_ts(s["start_s"]), end=fmt_ts(s["end_s"]), start_s=s["start_s"], end_s=s["end_s"])
        out.append(d)
    return out


def judgment_out(j: Judgment | None) -> dict | None:
    if j is None:
        return None
    return {"scores": {"hook": j.hook_s, "cliffhanger": j.cliff_s, "standalone": j.stand_s},
            "hook": j.hook, "cliffhanger": j.cliffhanger, "why": j.why, "weakness": j.weakness,
            "failure_tags": j.failure_tags, "judged_by": j.judged_by}


def promo_out(p: Promo) -> dict:
    c: Candidate = p.candidate
    j: Judgment | None = c.judgment
    scores = {"hook": j.hook_s, "cliffhanger": j.cliff_s, "standalone": j.stand_s} if j else {}
    return {
        "promo_id": p.id,
        "rank": p.rank,
        "segments": segments_out(c.segments_json),
        "duration_s": c.duration_s,
        "hook": j.hook if j else "",
        "cliffhanger": j.cliffhanger if j else "",
        "why": j.why if j else "",
        "rank_reason": p.rank_reason,
        "scores": {**scores, "final": p.final_score},
        "weakness": j.weakness if j else "",
        "failure_tags": j.failure_tags if j else [],
        "source": c.source,
        "candidate_id": c.id,
    }


def candidate_out(c: Candidate) -> dict:
    return {"candidate_id": c.id, "source": c.source, "episode": c.episode, "status": c.status,
            "reject_reason": c.reject_reason, "duration_s": c.duration_s, "segments": segments_out(c.segments_json),
            "proposer_notes": {k: v for k, v in (c.meta_json or {}).items() if k != "proposed_segments"},
            "detail": c.judgment.detail_json if c.judgment else None,
            "judgment": judgment_out(c.judgment)}


def run_out(r: Run) -> dict:
    return {"run_id": r.id, "show_id": r.show_id, "status": r.status, "last_finished_stage": r.stage,
            "progress": {k: v for k, v in (r.progress or {}).items() if k != "highlights_by_ep"}, "config": r.config_json, "error": r.error,
            "started_at": r.started_at, "finished_at": r.finished_at}
