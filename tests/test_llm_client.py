import json

import pytest
from sqlalchemy import select

from app.db.models import LLMCall
from app.db.session import SessionLocal
from app.llm.client import FakeClient, LLMError, TransientLLMError
from app.llm.limiter import RateLimiter
from app.llm.schemas import RankReasonOut

VARS = {"promos": [{"rank": 1, "episode": 1, "duration_s": 30, "final_score": 7, "hook": "h", "cliffhanger": "c",
                    "why": "w"}]}


def statuses():
    with SessionLocal() as db:
        return [c.status for c in db.scalars(select(LLMCall).order_by(LLMCall.id))]


def test_cache_makes_second_call_free():
    client = FakeClient(SessionLocal)
    a = client.generate("rank_reason", "v1", VARS, RankReasonOut)
    b = client.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert a == b and client.calls == 1
    assert statuses() == ["ok", "cache_hit"]


def test_invalid_json_retried_once_then_ok():
    replies = iter(["not json", json.dumps({"reasons": [{"rank": 1, "reason": "ok"}]})])
    prompts = []

    def responder(task, prompt, variables):
        prompts.append(prompt)
        return next(replies)

    out = FakeClient(SessionLocal, responder=responder).generate("rank_reason", "v1", VARS, RankReasonOut)
    assert out.reasons[0].reason == "ok"
    assert "previous reply was not valid" in prompts[1]
    assert statuses() == ["ok", "invalid_json", "ok"]


def test_invalid_twice_raises_llm_error():
    client = FakeClient(SessionLocal, responder=lambda *a: "{}")
    with pytest.raises(LLMError):
        client.generate("rank_reason", "v1", VARS, RankReasonOut)


def test_transient_errors_back_off_then_succeed():
    sleeps, calls = [], {"n": 0}

    class Flaky(FakeClient):
        def _call(self, *a, **k):
            calls["n"] += 1
            if calls["n"] < 3:
                raise TransientLLMError("429")
            return super()._call(*a, **k)

    out = Flaky(SessionLocal, sleep=sleeps.append).generate("rank_reason", "v1", VARS, RankReasonOut)
    assert out.reasons and sleeps == [2, 4]


def test_transient_errors_give_up_after_five_tries():
    sleeps = []

    class Down(FakeClient):
        def _call(self, *a, **k):
            raise TransientLLMError("503")

    with pytest.raises(LLMError):
        Down(SessionLocal, sleep=sleeps.append).generate("rank_reason", "v1", VARS, RankReasonOut)
    assert sleeps == [2, 4, 8, 16]


def test_rate_limiter_waits_when_bucket_empty():
    now, slept = [0.0], []

    def sleep(s):
        slept.append(s)
        now[0] += s

    lim = RateLimiter(rpm=2, sleep=sleep, clock=lambda: now[0])
    lim.acquire(); lim.acquire(); lim.acquire()
    assert slept and abs(sum(slept) - 30.0) < 1e-6
