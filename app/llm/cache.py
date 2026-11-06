import hashlib

from sqlalchemy.orm import Session, sessionmaker

from app.db.models import LLMCache


def cache_key(model: str, task: str, prompt_version: str, rendered_prompt: str) -> str:
    raw = "\x1f".join([model, task, prompt_version, rendered_prompt])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class LLMCacheStore:
    def __init__(self, session_factory: sessionmaker[Session]):
        self.session_factory = session_factory

    def get(self, key: str) -> str | None:
        with self.session_factory() as db:
            row = db.get(LLMCache, key)
            return row.response_json if row else None

    def put(self, key: str, task: str, prompt_version: str, response_json: str) -> None:
        with self.session_factory() as db:
            db.merge(LLMCache(key=key, task=task, prompt_version=prompt_version, response_json=response_json))
            db.commit()
