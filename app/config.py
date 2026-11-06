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

    admin_token: str = ""
    use_llm: bool = True
    default_prompt_version: str = "v1"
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

    # Candidate generation
    rule_windows_per_episode: int = 2
    max_proposals_per_episode: int = 4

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
