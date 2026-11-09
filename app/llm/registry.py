"""Which LLM a run uses: the active provider saved from the Settings page, else environment variables.

Kinds:
  gemini       Google Gemini via google-genai, several keys rotated by the key router.
  huggingface  Hugging Face Inference Providers (OpenAI-compatible router).
  openai       Any OpenAI-compatible endpoint: OpenAI, vLLM, Together, OpenRouter, or Kuku's own model.
LLM_PROVIDER=fake (tests, offline demo) overrides everything.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import HF_DEFAULT_MODELS, HF_ROUTER, Settings, get_settings, openai_settings
from app.db.models import LLMProvider
from app.secrets import decrypt

KINDS = ("gemini", "huggingface", "openai")
KIND_LABELS = {"gemini": "Google Gemini", "huggingface": "Hugging Face", "openai": "Custom (OpenAI-compatible)"}


def defaults(kind: str, s: Settings | None = None) -> dict:
    s = s or get_settings()
    if kind == "gemini":
        return {"base_url": "", "models": s.model_list}
    if kind == "huggingface":
        return {"base_url": HF_ROUTER, "models": [m.strip() for m in HF_DEFAULT_MODELS.split(",")]}
    return {"base_url": "", "models": []}


@dataclass
class LLMConfig:
    kind: str
    models: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    base_url: str = ""
    json_mode: str = "schema"
    label: str = ""
    source: str = "env"  # settings | env | fake

    def ready(self) -> bool:
        if self.kind == "fake":
            return True
        if not (self.models and self.keys):
            return False
        return self.kind == "gemini" or bool(self.base_url)

    def fingerprint(self) -> str:
        raw = "|".join([self.kind, ",".join(self.models), self.base_url, self.json_mode, *self.keys])
        return hashlib.sha256(raw.encode()).hexdigest()

    def public(self) -> dict:
        """Safe to show: never includes keys."""
        return {"kind": self.kind, "label": self.label or KIND_LABELS.get(self.kind, self.kind),
                "models": self.models, "base_url": self.base_url, "keys": len(self.keys), "source": self.source,
                "ready": self.ready()}


def from_row(row: LLMProvider) -> LLMConfig:
    d = defaults(row.kind)
    keys = [k for k in (decrypt(x["enc"]) for x in row.keys or []) if k]
    return LLMConfig(kind=row.kind, models=list(row.models or d["models"]), keys=keys,
                     base_url=row.base_url or d["base_url"], json_mode=row.json_mode or "schema",
                     label=row.label, source="settings")


def from_env(s: Settings) -> LLMConfig | None:
    if s.llm_provider == "gemini":
        return LLMConfig(kind="gemini", models=s.model_list, keys=s.api_keys, source="env")
    if (o := openai_settings(s)) is not None:
        return LLMConfig(kind=s.llm_provider, models=o["models"], keys=[o["api_key"]], base_url=o["base_url"],
                         json_mode=s.openai_json_mode, source="env")
    return None


def effective_config(db: Session) -> LLMConfig | None:
    s = get_settings()
    if s.llm_provider == "fake":
        return LLMConfig(kind="fake", models=["fake"], source="fake")
    row = db.scalar(select(LLMProvider).where(LLMProvider.active.is_(True)))
    if row is not None:
        return from_row(row)
    return from_env(s)


def build_client(cfg: LLMConfig, session_factory):
    from app.llm.client import FakeClient, GeminiClient
    from app.llm.openai_compat import OpenAICompatClient

    s = get_settings()
    if cfg.kind == "fake":
        return FakeClient(session_factory)
    if cfg.kind == "gemini":
        return GeminiClient(session_factory, api_keys=cfg.keys, models=cfg.models, rpm=s.gemini_rpm,
                            timeout_s=s.gemini_timeout_s)
    return OpenAICompatClient(session_factory, base_url=cfg.base_url, api_key=cfg.keys[0], models=cfg.models,
                              rpm=s.openai_rpm, timeout_s=s.openai_timeout_s, json_mode=cfg.json_mode,
                              label=cfg.kind)
