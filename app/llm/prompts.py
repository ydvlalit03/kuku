"""Versioned prompt files: prompts/<task>/<version>.md with a simple front-matter header and a Jinja2 body."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, StrictUndefined

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
_env = Environment(undefined=StrictUndefined, keep_trailing_newline=True, autoescape=False)


@dataclass(frozen=True)
class PromptFile:
    task: str
    version: str
    meta: dict
    body: str

    def render(self, variables: dict) -> str:
        return _env.from_string(self.body).render(**variables).strip()


@lru_cache
def load_prompt(task: str, version: str) -> PromptFile:
    path = PROMPTS_DIR / task / f"{version}.md"
    if not path.exists():
        raise FileNotFoundError(f"prompt not found: {path}")
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    body = text
    if text.startswith("---"):
        _, header, body = text.split("---", 2)
        for line in header.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return PromptFile(task=task, version=version, meta=meta, body=body.lstrip("\n"))
