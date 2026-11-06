"""Settings read from environment variables (pydantic-settings). No .env file is loaded."""
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    database_url: str = "sqlite:///./promo_finder.db"

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_rpm: int = 8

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
