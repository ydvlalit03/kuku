"""The only module that talks to an LLM. Pipeline stages call LLMClient.generate().

generate() renders the versioned prompt, checks the cache, throttles, calls the model,
validates the JSON reply with Pydantic (one retry with the error appended), and logs the call.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import Protocol

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import LLMCall
from app.llm.cache import LLMCacheStore, cache_key
from app.llm.limiter import RateLimiter
from app.llm.prompts import load_prompt
from app.llm.router import KeyRouter, KeySlot, ModelPicker, NoKeyAvailable

log = logging.getLogger(__name__)

TEMPERATURE = {"highlights": 0.3, "boundaries": 0.2, "judge": 0.2, "rank_reason": 0.2, "show_bible": 0.2}


class LLMError(Exception):
    """Item failed after retries; the caller marks it failed and the run continues."""


class QuotaExhausted(LLMError):
    """Every key is cooling down for longer than the router will wait (e.g. daily free-tier quota).
    The orchestrator stops the run instead of failing each remaining item; resume continues later."""


class TransientLLMError(Exception):
    """429 / 5xx style error that is worth retrying with backoff."""


class LLMClient(Protocol):
    def generate(self, task: str, prompt_version: str, variables: dict, schema: type[BaseModel],
                 run_id: int | None = None) -> BaseModel: ...


class BaseLLMClient:
    model = "base"

    @property
    def cache_model(self) -> str:
        """Model name in the cache key. Gemini uses only the primary model, so editing the
        fallback list does not throw away cached answers."""
        return self.model
    backoff = (2, 4, 8, 16)  # seconds between tries; 5 tries max

    def __init__(self, session_factory: sessionmaker[Session], rpm: int = 0, sleep=time.sleep):
        self.session_factory = session_factory
        self.cache = LLMCacheStore(session_factory)
        self.limiter = RateLimiter(rpm, sleep=sleep)
        self.sleep = sleep
        self.calls = 0  # real (non-cached) model calls made by this client

    # --- subclass hook -------------------------------------------------------------------
    def _call(self, task: str, prompt: str, schema: type[BaseModel], temperature: float,
              variables: dict) -> tuple[str, int | None, int | None]:
        """Return (raw_text, tokens_in, tokens_out). Raise TransientLLMError to trigger backoff."""
        raise NotImplementedError

    # --- public API ----------------------------------------------------------------------
    def generate(self, task: str, prompt_version: str, variables: dict, schema: type[BaseModel],
                 run_id: int | None = None) -> BaseModel:
        prompt = load_prompt(task, prompt_version).render(variables)
        key = cache_key(self.cache_model, task, prompt_version, prompt)
        if (hit := self.cache.get(key)) is not None:
            try:
                out = schema.model_validate_json(hit)
                self._log(run_id, task, prompt_version, 0, None, None, "cache_hit")
                return out
            except ValidationError:
                log.warning("stale cache entry for %s/%s ignored", task, prompt_version)

        temperature = TEMPERATURE.get(task, 0.2)
        attempt_prompt = prompt
        last_err: Exception | None = None
        for attempt in range(2):  # first try + one retry with the validation error
            text = self._call_with_backoff(task, prompt_version, attempt_prompt, schema, temperature,
                                           variables, run_id)
            try:
                out = schema.model_validate_json(_strip_fences(text))
            except ValidationError as e:
                last_err = e
                self._log(run_id, task, prompt_version, 0, None, None, "invalid_json")
                attempt_prompt = (f"{prompt}\n\nYour previous reply was not valid for the required JSON schema.\n"
                                  f"Error: {str(e)[:800]}\nReply again with JSON only.")
                continue
            self.cache.put(key, task, prompt_version, out.model_dump_json())
            return out
        raise LLMError(f"{task}: invalid output after retry: {last_err}")

    def _call_with_backoff(self, task, prompt_version, prompt, schema, temperature, variables, run_id) -> str:
        self._run_id = run_id
        self._prompt_version = prompt_version
        for i in range(len(self.backoff) + 1):
            self.limiter.acquire()
            t0 = time.monotonic()
            try:
                text, tin, tout, *rest = self._call(task, prompt, schema, temperature, variables)
                meta = rest[0] if rest else {}
            except QuotaExhausted:
                self._log(run_id, task, prompt_version, int((time.monotonic() - t0) * 1000), None, None, "quota_exhausted")
                raise
            except TransientLLMError as e:
                self._log(run_id, task, prompt_version, int((time.monotonic() - t0) * 1000), None, None, "retryable_error")
                if i == len(self.backoff):
                    raise LLMError(f"{task}: gave up after {i + 1} tries: {e}") from e
                self.sleep(self.backoff[i])
                continue
            except LLMError:  # already classified by the client (bad key, bad request)
                raise
            except Exception as e:  # non-retryable
                self._log(run_id, task, prompt_version, int((time.monotonic() - t0) * 1000), None, None, "error")
                raise LLMError(f"{task}: {e}") from e
            self.calls += 1
            self._log(run_id, task, prompt_version, int((time.monotonic() - t0) * 1000), tin, tout, "ok", **meta)
            return text
        raise LLMError(f"{task}: unreachable")

    def _log(self, run_id, task, prompt_version, latency_ms, tin, tout, status, model=None, key_slot=None) -> None:
        with self.session_factory() as db:
            db.add(LLMCall(run_id=run_id, task=task, prompt_version=prompt_version, latency_ms=latency_ms,
                           tokens_in=tin, tokens_out=tout, status=status, model=model, key_slot=key_slot))
            db.commit()


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t)
    return t


class GeminiClient(BaseLLMClient):
    """Gemini over one or more free-tier keys and an ordered list of fallback models (see router.py)."""

    def __init__(self, session_factory, api_keys: list[str] | str, models: list[str] | str, rpm: int,
                 timeout_s: float = 90.0, sleep=time.sleep, clock=time.monotonic):
        super().__init__(session_factory, rpm=0, sleep=sleep)  # rate limits are per key, in the router
        from google import genai  # imported lazily so tests never need the SDK configured
        from google.genai import types

        keys = [api_keys] if isinstance(api_keys, str) else list(api_keys)
        self.model_list = [models] if isinstance(models, str) else list(models)
        self.model = ",".join(self.model_list)
        self.router = KeyRouter(keys, rpm, clock=clock, sleep=sleep)
        self.picker = ModelPicker(self.model_list, clock=clock)
        http = types.HttpOptions(timeout=int(timeout_s * 1000))
        self.clients = {s.index: genai.Client(api_key=s.key, http_options=http) for s in self.router.slots}

    @property
    def cache_model(self) -> str:
        return self.model_list[0]

    def _request(self, slot: KeySlot, model: str, prompt, schema, temperature):
        """One HTTP call; kept separate so tests can stub it."""
        from google.genai import types

        return self.clients[slot.index].models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature, response_mime_type="application/json",
                                               response_schema=schema))

    def _call(self, task, prompt, schema, temperature, variables):
        last_err = "no attempt made"
        max_attempts = 2 * len(self.router.slots) * len(self.model_list) + 2
        for _ in range(max_attempts):
            order = self.picker.order()
            if not order:
                raise LLMError(f"{task}: no usable model ({last_err})")
            model = order[0]
            try:
                slot = self.router.acquire(model)
            except NoKeyAvailable as e:
                if "no usable key" in str(e):
                    self.picker.kill(model)  # no key can use this model
                    last_err = str(e)
                    continue
                raise QuotaExhausted(f"{task}: every Gemini key is out of quota ({e}); resume the run later") from e
            t0 = time.monotonic()
            try:
                resp = self._request(slot, model, prompt, schema, temperature)
            except Exception as e:  # classify by HTTP status
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                msg = str(e)
                last_err = f"{slot.label}/{model}: {code} {type(e).__name__} {msg[:200]}"
                ms = int((time.monotonic() - t0) * 1000)
                if code == 429:
                    cool = self.router.rate_limited(slot, msg)
                    outcome = "rate_limited"
                elif code == 404:
                    self.router.unsupported(slot, model)
                    outcome = "model_unsupported"
                elif code in (401, 403) or (code == 400 and re.search(r"api[ _]?key", msg, re.I)):
                    self.router.disable(slot, f"{code}: {msg[:120]}")
                    outcome = "key_disabled"
                elif code is None or code >= 500 or code == 408:  # overload, timeout, network
                    self.picker.overloaded(model)
                    outcome = "overloaded" if code else "timeout_or_network"
                else:
                    raise
                log.warning("gemini %s: %s on %s after %dms: %s", outcome, slot.label, model, ms, last_err[:160])
                self._log(getattr(self, "_run_id", None), task, getattr(self, "_prompt_version", "?"), ms,
                          None, None, outcome, model=model, key_slot=slot.index)
                continue
            usage = getattr(resp, "usage_metadata", None)
            tin = getattr(usage, "prompt_token_count", None) if usage else None
            tout = getattr(usage, "candidates_token_count", None) if usage else None
            return resp.text or "", tin, tout, {"model": model, "key_slot": slot.index}
        raise TransientLLMError(f"{task}: every key/model failed; last: {last_err}")

    def status(self) -> dict:
        return {"keys": self.router.status(), "models": self.picker.order(), "dead_models": sorted(self.picker.dead)}


Responder = Callable[[str, str, dict], str]


class FakeClient(BaseLLMClient):
    """Deterministic offline client. Returns valid JSON built from the prompt variables.
    Pass `responder(task, prompt, variables) -> str` to script replies (e.g. broken JSON in tests)."""

    model = "fake"

    def __init__(self, session_factory, responder: Responder | None = None, sleep=lambda s: None):
        super().__init__(session_factory, rpm=0, sleep=sleep)
        self.responder = responder

    def _call(self, task, prompt, schema, temperature, variables):
        if self.responder:
            return self.responder(task, prompt, variables), None, None
        return json.dumps(default_fake_reply(task, variables)), None, None


def _transcript_times(transcript: str, dialogue_only: bool = True) -> list[tuple[str, float]]:
    out = []
    for ln in transcript.splitlines():
        if dialogue_only and '"' not in ln:
            continue
        m = re.match(r"^(E\d+-\d+) \[(\d+):(\d+(?:\.\d+)?)\]", ln)
        if m:
            out.append((m[1], int(m[2]) * 60 + float(m[3])))
    return out


def default_fake_reply(task: str, variables: dict) -> dict:
    """Deterministic, schema-valid replies built from the prompt variables (no model involved)."""
    if task == "show_bible":
        return {"premise": "A fake premise.", "audience": "female_lead", "characters": [], "episode_twists": []}
    if task == "highlights":
        lines = _transcript_times(variables["episode_transcript"])
        if len(lines) < 4:
            return {"moments": []}
        picks = [lines[len(lines) // 3], lines[2 * len(lines) // 3]]
        return {"moments": [{"start_event_id": eid, "end_event_id": eid, "rule": "face_off",
                             "reason": "fake highlight", "points": 6 - i} for i, (eid, _) in enumerate(picks)]}
    if task == "boundaries":
        def around(ids, frac):
            i = min(len(ids) - 1, int(len(ids) * frac))
            return ids[max(0, i - 1):i + 2]
        return {"picks": [{"highlight_id": h["highlight_id"], "openings": around(h["open_ids"], 0.6),
                           "opening_reason": "fake opening", "endings": around(h["end_ids"], 0.4),
                           "ending_reason": "fake ending"} for h in variables["highlights"]]}
    if task == "judge":
        out = []
        for c in variables["clips"]:
            ids = re.findall(r"^(E\d+-\d+) ", c["transcript"], flags=re.M)

            def dim(eid, score):
                return {"evidence_event_id": eid, "reasoning": "fake reasoning", "score": score,
                        "confidence": "medium"}
            out.append({"clip_id": c["clip_id"], "hook": dim(ids[0], 7), "cliffhanger": dim(ids[-1], 6),
                        "standalone": dim(ids[0], 6), "hook_line": "fake hook", "cliffhanger_line": "fake cliffhanger",
                        "why": "fake why", "weakness": "fake weakness", "trope": "face-off", "spoiler": "low",
                        "failure_tags": []})
        return {"judgments": out}
    if task == "rank_reason":
        return {"reasons": [{"rank": p["rank"], "reason": f"Fake reason for rank {p['rank']}"}
                            for p in variables["promos"]]}
    raise ValueError(f"no fake reply for task {task}")
