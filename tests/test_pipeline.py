import json

import pytest

from sqlalchemy import func, select

from app.config import get_settings
from app.db.models import Candidate, Judgment, LLMCall, Promo, Run
from app.db.session import SessionLocal
from app.llm.client import FakeClient, default_fake_reply
from app.pipeline.common import load_show
from app.pipeline.orchestrator import STAGES, LLMRequired, resolve_config, run_pipeline
from app.pipeline.validator import cuts_on_boundaries


def new_run(db, show_id, body):
    cfg = resolve_config(body, get_settings(), llm_available=True)
    run = Run(show_id=show_id, config_json=cfg, prompt_versions=cfg["prompt_versions"])
    db.add(run)
    db.commit()
    return run.id


def promos(db, run_id):
    return db.scalars(select(Promo).where(Promo.run_id == run_id).order_by(Promo.rank)).all()


def real_calls(db, run_id):
    return db.scalar(select(func.count(LLMCall.id)).where(LLMCall.run_id == run_id, LLMCall.status == "ok"))


def fake():
    return FakeClient(SessionLocal)


def test_full_show_llm_only(db, sample_show):
    run_id = new_run(db, sample_show.id, {})
    run_pipeline(run_id, SessionLocal, fake)
    db.expire_all()
    run = db.get(Run, run_id)
    assert run.status == "done" and run.stage == "rank", run.error
    assert run.progress["bible"].endswith("female_lead rulebook")
    cands = db.scalars(select(Candidate).where(Candidate.run_id == run_id)).all()
    assert cands and {c.source for c in cands} == {"llm"}
    assert all(c.meta_json["highlight"]["rule"] for c in cands)
    ps = promos(db, run_id)
    assert len(ps) == 30
    show = load_show(db, sample_show.id)
    per_ep = {}
    for p in ps:
        c = p.candidate
        assert 20 <= c.duration_s <= 60
        assert cuts_on_boundaries(c.segments_json, show)
        assert c.judgment.judged_by == "llm"
        sig = c.judgment.detail_json["signals"]
        assert -0.3 <= sig["bonus"] <= 0.5
        per_ep[c.episode] = per_ep.get(c.episode, 0) + 1
    assert max(per_ep.values()) <= 3
    assert [p.rank for p in ps] == list(range(1, 31))
    assert all(ps[i].final_score >= ps[i + 1].final_score for i in range(29))


def test_llm_run_on_three_episodes_and_cache(db, sample_show):
    body = {"episodes": [1, 2, 3]}
    run1 = new_run(db, sample_show.id, body)
    run_pipeline(run1, SessionLocal, fake)
    db.expire_all()
    assert db.get(Run, run1).status == "done", db.get(Run, run1).error
    assert real_calls(db, run1) == 1 + 3 + 3 + 3 + 1  # bible + highlights + boundaries + judge + rank reason
    assert all(p.candidate.judgment.judged_by == "llm" for p in promos(db, run1))

    run2 = new_run(db, sample_show.id, body)
    run_pipeline(run2, SessionLocal, fake)
    db.expire_all()
    assert db.get(Run, run2).status == "done"
    assert real_calls(db, run2) == 0  # every call served from cache or the stored bible


def test_broken_judge_reply_leaves_clips_unranked(db, sample_show):
    def responder(task, prompt, variables):
        if task == "judge" and variables["episode_number"] == 4:
            return "{broken"
        return json.dumps(default_fake_reply(task, variables))

    run_id = new_run(db, sample_show.id, {"episodes": [4, 5]})
    run_pipeline(run_id, SessionLocal, lambda: FakeClient(SessionLocal, responder=responder))
    db.expire_all()
    run = db.get(Run, run_id)
    assert run.status == "done", run.error
    assert any("judge failed for episode 4" in n for n in run.progress["notes"])
    eps = {p.candidate.episode for p in promos(db, run_id)}
    assert eps == {5}


def test_hook_evidence_outside_opening_is_capped(db, sample_show):
    def responder(task, prompt, variables):
        reply = default_fake_reply(task, variables)
        if task == "judge":
            for j in reply["judgments"]:
                j["hook"]["score"] = 9.5  # evidence stays the clip's first line: passes
                j["cliffhanger"]["score"] = 9.5
                j["cliffhanger"]["evidence_event_id"] = j["hook"]["evidence_event_id"]  # first line: not at the cut
        return json.dumps(reply)

    run_id = new_run(db, sample_show.id, {"episodes": [6]})
    run_pipeline(run_id, SessionLocal, lambda: FakeClient(SessionLocal, responder=responder))
    db.expire_all()
    judged = db.scalars(select(Judgment).join(Candidate).where(Candidate.run_id == run_id)).all()
    assert judged
    for j in judged:
        assert j.hook_s == 9.5 and j.detail_json["checks"]["hook_in_open"]
        assert j.cliff_s == 5.0 and "cliff_not_at_cut" in j.failure_tags
        assert j.detail_json["cliffhanger"]["llm_score"] == 9.5


def test_resume_continues_after_last_finished_stage(db, sample_show):
    run_id = new_run(db, sample_show.id, {"episodes": [1, 2, 3, 4]})

    import app.pipeline.orchestrator as orch
    original = orch.STAGE_FNS["judge"]
    orch.STAGE_FNS["judge"] = lambda ctx: (_ for _ in ()).throw(RuntimeError("killed"))
    try:
        run_pipeline(run_id, SessionLocal, fake)
    finally:
        orch.STAGE_FNS["judge"] = original
    db.expire_all()
    run = db.get(Run, run_id)
    assert run.status == "failed" and run.stage == "validate"
    cand_ids = {c.id for c in db.scalars(select(Candidate).where(Candidate.run_id == run_id))}

    run_pipeline(run_id, SessionLocal, fake)
    db.expire_all()
    run = db.get(Run, run_id)
    assert run.status == "done" and run.stage == STAGES[-1]
    # earlier stages were not redone: same candidate rows
    assert {c.id for c in db.scalars(select(Candidate).where(Candidate.run_id == run_id))} == cand_ids
    assert promos(db, run_id)


def test_no_llm_means_no_run():
    with pytest.raises(LLMRequired):
        resolve_config({}, get_settings(), llm_available=False)


def test_export_import_roundtrip(db, sample_show):
    from app.seed import export_run, import_run

    run_id = new_run(db, sample_show.id, {"episodes": [1, 2]})
    run_pipeline(run_id, SessionLocal, fake)
    data = export_run(db, run_id)
    assert data["promos"] and data["candidates"]
    new_id = import_run(db, sample_show.id, json.loads(json.dumps(data)))
    db.expire_all()
    old, new = promos(db, run_id), promos(db, new_id)
    assert [(p.rank, p.final_score, p.candidate.segments_json) for p in old] == \
           [(p.rank, p.final_score, p.candidate.segments_json) for p in new]
    assert all(p.candidate.judgment.detail_json for p in new)
    assert db.get(Run, new_id).status == "done"


def test_quota_exhausted_stops_run_for_resume(db, sample_show):
    from app.llm.client import QuotaExhausted

    class OutOfQuota(FakeClient):
        def _call(self, task, prompt, schema, temperature, variables):
            if task == "judge":
                raise QuotaExhausted("judge: every Gemini key is out of quota")
            return super()._call(task, prompt, schema, temperature, variables)

    run_id = new_run(db, sample_show.id, {"episodes": [7, 8]})
    run_pipeline(run_id, SessionLocal, lambda: OutOfQuota(SessionLocal))
    db.expire_all()
    run = db.get(Run, run_id)
    assert run.status == "failed" and run.stage == "validate" and "QuotaExhausted" in run.error
    assert not any("judge failed" in n for n in run.progress.get("notes", []))

    run_pipeline(run_id, SessionLocal, fake)  # quota back: resume finishes from the judge stage
    db.expire_all()
    assert db.get(Run, run_id).status == "done" and promos(db, run_id)
