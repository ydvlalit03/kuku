import json

import pytest
from sqlalchemy import select

from app.db.models import LLMCall
from app.db.session import SessionLocal
from app.llm.client import GeminiClient, LLMError
from app.llm.router import KeyRouter, NoKeyAvailable, retry_delay_s
from app.llm.schemas import RankReasonOut

VARS = {"promos": [{"rank": 1, "episode": 1, "duration_s": 30, "final_score": 7, "hook": "h", "cliffhanger": "c",
                    "why": "w"}]}
OK = json.dumps({"reasons": [{"rank": 1, "reason": "ok"}]})


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class ApiErr(Exception):
    def __init__(self, code, msg=""):
        super().__init__(f"{code} {msg}")
        self.code = code


class Resp:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = None


def make_client(script, keys=("k-one-aaaaaaaa", "k-two-bbbbbbbb", "k-three-cccccc"), models=("m1", "m2"), rpm=8):
    """script(slot_index, model) -> text or raises. Records calls."""
    clock = FakeClock()
    c = GeminiClient(SessionLocal, api_keys=list(keys), models=list(models), rpm=rpm, sleep=clock.sleep, clock=clock)
    c.seen = []

    def request(slot, model, prompt, schema, temperature):
        c.seen.append((slot.index, model))
        return Resp(script(slot.index, model))

    c._request = request
    c.clock = clock
    return c


def test_round_robin_across_keys():
    c = make_client(lambda k, m: OK)
    for i in range(6):
        c.generate("rank_reason", "v1", {**VARS, "promos": [{**VARS["promos"][0], "rank": 1, "why": str(i)}]},
                   RankReasonOut)
    assert [k for k, _ in c.seen] == [1, 2, 3, 1, 2, 3]
    with SessionLocal() as db:
        rows = db.scalars(select(LLMCall).where(LLMCall.status == "ok").order_by(LLMCall.id)).all()
    assert [r.key_slot for r in rows] == [1, 2, 3, 1, 2, 3] and rows[0].model == "m1"


def test_429_cools_key_and_moves_on():
    def script(k, m):
        if k == 1:
            raise ApiErr(429, "Quota exceeded. retryDelay: '37s'")
        return OK

    c = make_client(script)
    c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert c.seen == [(1, "m1"), (2, "m1")]
    slot1 = c.router.slots[0]
    assert slot1.cooldown_until == pytest.approx(38.0)
    assert c.router.status()[0]["masked"].startswith("k-one-") and "aaaaaaaa" not in c.router.status()[0]["masked"]


def test_invalid_key_disabled_and_404_model_skipped_per_key():
    def script(k, m):
        if k == 1:
            raise ApiErr(400, "API key not valid. Please pass a valid API key.")
        if k == 2 and m == "m1":
            raise ApiErr(404, "model no longer available to new users")
        return OK

    c = make_client(script)
    c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert c.seen == [(1, "m1"), (2, "m1"), (3, "m1")]
    assert c.router.slots[0].disabled and "m1" in c.router.slots[1].unsupported_models


def test_overloaded_model_falls_back_to_next():
    def script(k, m):
        if m == "m1":
            raise ApiErr(503, "high demand")
        return OK

    c = make_client(script)
    c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert c.seen == [(1, "m1"), (2, "m2")]
    with SessionLocal() as db:
        assert db.scalar(select(LLMCall.model).where(LLMCall.status == "ok")) == "m2"


def test_all_keys_dead_raises_llm_error():
    c = make_client(lambda k, m: (_ for _ in ()).throw(ApiErr(403, "permission denied")))
    with pytest.raises(LLMError):
        c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert all(s.disabled for s in c.router.slots)


def test_router_waits_for_rate_token():
    clock = FakeClock()
    r = KeyRouter(["a" * 20, "b" * 20], rpm=1, clock=clock, sleep=clock.sleep)
    assert [r.acquire("m").index for _ in range(2)] == [1, 2]
    s = r.acquire("m")  # both buckets empty -> waits ~60 s
    assert s.index in (1, 2) and clock.t >= 59
    r.disable(r.slots[0], "x")
    r.unsupported(r.slots[1], "m")
    with pytest.raises(NoKeyAvailable):
        r.acquire("m")


def test_retry_delay_parsing():
    assert retry_delay_s("retryDelay: '12s'") == 13.0
    assert retry_delay_s('"retryDelay": "7s"') == 8.0
    assert retry_delay_s("GenerateRequestsPerDayPerProjectPerModel exceeded") == 3600.0
    assert retry_delay_s("something else") == 60.0


def test_cache_survives_fallback_list_change():
    a = make_client(lambda k, m: OK, models=("m1", "m2"))
    a.generate("rank_reason", "v1", VARS, RankReasonOut)
    b = make_client(lambda k, m: OK, models=("m1", "m3", "m4"))
    b.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert b.seen == []  # same primary model -> cache hit
    c = make_client(lambda k, m: OK, models=("m9", "m1"))
    c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert c.seen == [(1, "m9")]  # new primary model -> fresh answer
