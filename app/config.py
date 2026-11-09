"""Settings read from environment variables (pydantic-settings). No .env file is loaded."""
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    database_url: str = "sqlite:///./promo_finder.db"

    gemini_api_key: str | None = None  # single key (kept for compatibility)
    gemini_api_keys: str = ""  # comma-separated free-tier keys; the router rotates across them
    gemini_model: str = "gemini-3.5-flash"
    # comma-separated fallback order; empty = GEMINI_MODEL only. Lite models keep runs going when Flash is overloaded.
    gemini_models: str = "gemini-3.5-flash,gemini-3-flash-preview,gemini-3.5-flash-lite,gemini-3.1-flash-lite"
    gemini_rpm: int = 8  # per key
    gemini_timeout_s: float = 90.0

    # gemini | huggingface | openai | fake (offline FakeClient: tests and local demos without a key)
    llm_provider: str = "gemini"

    # OpenAI-compatible providers (huggingface uses the HF router; openai = any compatible endpoint)
    hf_token: str | None = None
    openai_base_url: str = ""  # empty + huggingface -> https://router.huggingface.co/v1
    openai_api_key: str | None = None
    # comma-separated fallback order; empty + huggingface -> HF_DEFAULT_MODELS
    openai_models: str = ""
    openai_rpm: int = 30
    openai_timeout_s: float = 120.0
    openai_json_mode: str = "schema"  # schema | object | prompt (auto-downgrades per model on 400)

    admin_token: str = ""
    seed_on_start: bool = False

    # Hard rules for a promo clip
    min_clip_s: float = 20.0
    max_clip_s: float = 60.0
    end_pad_s: float = 0.3

    # Ranking
    weight_hook: float = 0.4
    weight_cliffhanger: float = 0.4
    weight_standalone: float = 0.2
    top_n: int = 30
    max_per_episode: int = 3
    rank_reason_top: int = 10

    # Deterministic script signals (slap in the opening, open last line, ...) add at most this much
    # to a clip's 0–10 final score. Kept small: candidates and scores come from the LLM.
    signal_bonus_max: float = 0.5

    # Candidate generation (LLM only)
    max_highlights_per_episode: int = 5
    max_highlight_core_s: float = 30.0
    highlights_for_boundaries: int = 3  # top highlights per episode that get a promo built around them

    @field_validator("database_url")
    @classmethod
    def _psycopg_driver(cls, v: str) -> str:
        # Railway hands out postgres:// or postgresql:// URLs; SQLAlchemy needs the psycopg (v3) driver form.
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix):]
        return v

    @property
    def api_keys(self) -> list[str]:
        keys = [k.strip() for k in self.gemini_api_keys.split(",") if k.strip()]
        if self.gemini_api_key and self.gemini_api_key.strip():
            keys.append(self.gemini_api_key.strip())
        return list(dict.fromkeys(keys))

    @property
    def model_list(self) -> list[str]:
        models = [m.strip() for m in self.gemini_models.split(",") if m.strip()]
        return list(dict.fromkeys(models or [self.gemini_model]))


HF_ROUTER = "https://router.huggingface.co/v1"
# Picked 9 Nov 2026 from the HF router catalog (live, JSON-schema output, 1M context) and BenchLM's
# open-weight board: DeepSeek V4.1 Flash (#4, $0.20/$0.60 per M tokens), GLM-5.3 (#10), Qwen3.8-27B.
HF_DEFAULT_MODELS = "deepseek-ai/DeepSeek-V4.1-Flash,zai-org/GLM-5.3,Qwen/Qwen3.8-27B"


def openai_settings(s: "Settings") -> dict | None:
    """base_url / api_key / models for the OpenAI-compatible client, or None if not configured."""
    if s.llm_provider == "huggingface":
        key = s.hf_token or s.openai_api_key
        base, models = s.openai_base_url or HF_ROUTER, s.openai_models or HF_DEFAULT_MODELS
    elif s.llm_provider == "openai":
        key, base, models = s.openai_api_key, s.openai_base_url, s.openai_models
    else:
        return None
    model_list = list(dict.fromkeys(m.strip() for m in models.split(",") if m.strip()))
    if not (key and base and model_list):
        return None
    return {"base_url": base, "api_key": key, "models": model_list}


def llm_ready(s: "Settings") -> bool:
    if s.llm_provider == "fake":
        return True
    if s.llm_provider == "gemini":
        return bool(s.api_keys)
    return openai_settings(s) is not None


@lru_cache
def get_settings() -> Settings:
    return Settings()
