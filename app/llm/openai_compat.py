"""OpenAI-compatible chat-completions client: Hugging Face Inference Providers, OpenAI, vLLM, Together,
OpenRouter, Gemini's /openai endpoint — anything that speaks POST {base_url}/chat/completions.

Swapping the model is configuration only (LLM_PROVIDER, OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODELS).
Everything else (prompt files, cache, Pydantic validation with one repair retry, logging) comes from
BaseLLMClient, exactly as for Gemini.

Structured output: the request asks for `response_format: json_schema`. Not every provider supports it,
so a 400/422 that mentions the format switches that model to `json_object`, then to plain prompting with
the schema appended. The Pydantic check after the call is what actually guarantees the shape.
"""
from __future__ import annotations

import json
import logging
import re
import time

import httpx
from pydantic import BaseModel

from app.llm.client import BaseLLMClient, LLMError, QuotaExhausted, TransientLLMError

log = logging.getLogger(__name__)

HF_ROUTER = "https://router.huggingface.co/v1"
JSON_MODES = ("schema", "object", "prompt")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
FORMAT_HINTS = ("response_format", "json_schema", "json_object", "structured", "schema")


def inline_schema(schema: type[BaseModel]) -> dict:
    """Pydantic JSON schema with $defs inlined; some providers reject $ref."""
    raw = schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(raw)


def extract_json(text: str) -> str:
    """Drop <think> blocks and any prose around the outermost JSON object."""
    t = THINK_RE.sub("", text or "").strip()
    if t.startswith("{"):
        return t
    start, end = t.find("{"), t.rfind("}")
    return t[start:end + 1] if start != -1 and end > start else t


class OpenAICompatClient(BaseLLMClient):
    def __init__(self, session_factory, *, base_url: str, api_key: str, models: list[str], rpm: int = 0,
                 timeout_s: float = 120.0, json_mode: str = "schema", sleep=time.sleep,
                 transport: httpx.BaseTransport | None = None, label: str = "openai"):
        super().__init__(session_factory, rpm=rpm, sleep=sleep)
        if not models:
            raise ValueError("OPENAI_MODELS is empty")
        self.base_url = base_url.rstrip("/")
        self.model_list = models
        self.model = models[0]
        self.label = label
        self.start_mode = json_mode if json_mode in JSON_MODES else "schema"
        self.mode: dict[str, str] = {}  # per model: json mode that works
        self.dead: dict[str, str] = {}  # per model: why it was dropped (404, auth)
        self.cool_until: dict[str, float] = {}
        self.http = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport,
                                 headers={"Authorization": f"Bearer {api_key}"})

    @property
    def cache_model(self) -> str:
        return f"{self.label}:{self.model_list[0]}"

    def _body(self, model: str, prompt: str, schema: type[BaseModel], temperature: float, mode: str) -> dict:
        body = {"model": model, "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}]}
        if mode == "schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "schema": inline_schema(schema), "strict": False}}
        elif mode == "object":
            body["response_format"] = {"type": "json_object"}
        if mode != "schema":
            body["messages"][0]["content"] = (
                f"{prompt}\n\nThe reply must be one JSON object matching this JSON schema:\n"
                f"{json.dumps(inline_schema(schema))}")
        return body

    def _call(self, task, prompt, schema, temperature, variables):
        last_err, now = "no attempt made", time.monotonic()
        live = [m for m in self.model_list if m not in self.dead]
        if not live:
            raise LLMError(f"{task}: no usable model ({self.dead})")
        ready = [m for m in live if self.cool_until.get(m, 0) <= now] or live
        for model in ready:
            mode = self.mode.get(model, self.start_mode)
            while True:
                t0 = time.monotonic()
                try:
                    r = self.http.post("/chat/completions",
                                       json=self._body(model, prompt, schema, temperature, mode))
                except httpx.HTTPError as e:  # timeout / network: try the next model
                    last_err = f"{model}: {type(e).__name__} {e}"
                    self._log_fail(task, model, t0, "timeout_or_network")
                    self.cool_until[model] = time.monotonic() + 30
                    break
                if r.status_code == 200:
                    data = r.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    text = msg.get("content") or ""
                    if not text.strip():
                        last_err = f"{model}: empty reply"
                        self._log_fail(task, model, t0, "empty_reply")
                        break
                    self.mode[model] = mode
                    usage = data.get("usage") or {}
                    return (extract_json(text), usage.get("prompt_tokens"), usage.get("completion_tokens"),
                            {"model": model})
                detail = r.text[:300]
                last_err = f"{model}: HTTP {r.status_code} {detail}"
                if r.status_code in (400, 422) and mode != "prompt" and any(h in detail.lower() for h in FORMAT_HINTS):
                    self._log_fail(task, model, t0, "format_unsupported")
                    mode = JSON_MODES[JSON_MODES.index(mode) + 1]  # schema -> object -> prompt
                    continue
                if r.status_code == 402:
                    self._log_fail(task, model, t0, "quota_exhausted")
                    raise QuotaExhausted(f"{task}: {self.label} credits exhausted ({detail})")
                if r.status_code in (401, 403) or (r.status_code == 400 and "api key" in detail.lower()):
                    self._log_fail(task, model, t0, "key_disabled")
                    raise LLMError(f"{task}: {self.label} rejected the API key (HTTP {r.status_code})")
                if r.status_code == 404:
                    self.dead[model] = "404 not found"
                    self._log_fail(task, model, t0, "model_unsupported")
                    break
                if r.status_code == 429 or r.status_code >= 500:
                    self.cool_until[model] = time.monotonic() + 30
                    self._log_fail(task, model, t0, "rate_limited" if r.status_code == 429 else "overloaded")
                    break
                self._log_fail(task, model, t0, "error")
                if 400 <= r.status_code < 500:  # a bad request will not succeed on retry
                    raise LLMError(f"{task}: {last_err}")
                break
        raise TransientLLMError(last_err)

    def _log_fail(self, task, model, t0, status):
        log.warning("%s %s on %s: %s", self.label, status, model, task)
        self._log(self._run_id, task, self._prompt_version, int((time.monotonic() - t0) * 1000), None, None,
                  status, model=model)

    def status(self) -> dict:
        return {"base_url": self.base_url, "models": self.model_list, "json_mode": self.mode,
                "dropped": self.dead}
