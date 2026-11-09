import json

import httpx
import pytest
from sqlalchemy import select

from app.db.models import LLMCall
from app.db.session import SessionLocal
from app.llm.client import QuotaExhausted
from app.llm.openai_compat import OpenAICompatClient, extract_json, inline_schema
from app.llm.schemas import JudgeV2Out, RankReasonOut

VARS = {"promos": [{"rank": 1, "episode": 1, "duration_s": 30, "final_score": 7, "hook": "h", "cliffhanger": "c",
                    "why": "w"}]}
OK = json.dumps({"reasons": [{"rank": 1, "reason": "ok"}]})


def chat(content, tokens=(100, 20)):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}],
                                     "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}})


def make(handler, models=("m1", "m2")):
    seen = []

    def wrapped(request: httpx.Request):
        body = json.loads(request.content)
        seen.append((body["model"], (body.get("response_format") or {}).get("type", "none"),
                     request.headers["authorization"]))
        return handler(body)

    c = OpenAICompatClient(SessionLocal, base_url="https://router.example/v1", api_key="hf_test", models=list(models),
                           transport=httpx.MockTransport(wrapped), sleep=lambda s: None, label="huggingface")
    return c, seen


def test_json_schema_request_and_usage_logged():
    c, seen = make(lambda b: chat(OK))
    out = c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert out.reasons[0].reason == "ok"
    assert seen == [("m1", "json_schema", "Bearer hf_test")]
    with SessionLocal() as db:
        row = db.scalars(select(LLMCall).where(LLMCall.status == "ok")).one()
    assert (row.model, row.tokens_in, row.tokens_out) == ("m1", 100, 20)


def test_unsupported_schema_downgrades_to_json_object_then_remembers():
    def handler(b):
        if b.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, text='{"error": "response_format json_schema is not supported"}')
        return chat(OK)

    c, seen = make(handler)
    c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert [s[1] for s in seen] == ["json_schema", "json_object"]
    c.generate("rank_reason", "v1", {**VARS, "promos": [{**VARS["promos"][0], "why": "x"}]}, RankReasonOut)
    assert seen[-1][1] == "json_object"  # no second failed schema attempt


def test_overloaded_model_falls_back_and_404_drops_model():
    c, seen = make(lambda b: httpx.Response(503, text="busy") if b["model"] == "m1" else chat(OK))
    c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert [s[0] for s in seen] == ["m1", "m2"]

    c2, seen2 = make(lambda b: httpx.Response(404, text="model not found") if b["model"] == "m1" else chat(OK))
    for why in ("y", "z"):  # new prompts, so neither call is served from the cache c just filled
        c2.generate("rank_reason", "v1", {**VARS, "promos": [{**VARS["promos"][0], "why": why}]}, RankReasonOut)
    assert [s[0] for s in seen2] == ["m1", "m2", "m2"] and "m1" in c2.dead


def test_no_credits_raises_quota_exhausted():
    c, _ = make(lambda b: httpx.Response(402, text="You have exceeded your monthly included credits"))
    with pytest.raises(QuotaExhausted):
        c.generate("rank_reason", "v1", VARS, RankReasonOut)


def test_think_blocks_and_prose_are_stripped():
    c, _ = make(lambda b: chat("<think>let me reason</think>\nSure! Here it is:\n" + OK + "\nHope that helps."))
    assert c.generate("rank_reason", "v1", VARS, RankReasonOut).reasons[0].reason == "ok"
    assert extract_json("```json\n{\"a\": 1}\n```") == '{"a": 1}'


def test_inline_schema_has_no_refs():
    s = json.dumps(inline_schema(JudgeV2Out))
    assert "$ref" not in s and "$defs" not in s and "evidence_event_id" in s


def test_bad_key_fails_fast_without_retry():
    from app.llm.client import LLMError
    calls = []
    c, _ = make(lambda b: calls.append(1) or httpx.Response(400, text='{"error": "API key not valid. Please pass a valid API key."}'))
    with pytest.raises(LLMError, match="rejected the API key"):
        c.generate("rank_reason", "v1", VARS, RankReasonOut)
    assert len(calls) == 1
