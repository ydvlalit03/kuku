"""Stage 2: show bible — one LLM call per show, cached per (show, prompt version)."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Episode, ShowBible
from app.llm.client import LLMClient
from app.llm.schemas import ShowBibleOut, ShowBibleV2Out


def get_or_build_bible(db: Session, client: LLMClient, show_id: int, version: str,
                       run_id: int | None = None) -> dict:
    row = db.scalar(select(ShowBible).where(ShowBible.show_id == show_id, ShowBible.prompt_version == version))
    if row:
        return row.json
    eps = db.scalars(select(Episode).where(Episode.show_id == show_id).order_by(Episode.number)).all()
    variables = {"episodes": [{"number": e.number, "logline": e.logline, "continuity": e.continuity} for e in eps]}
    out = client.generate("show_bible", version, variables, ShowBibleOut if version == "v1" else ShowBibleV2Out,
                          run_id=run_id)
    data = out.model_dump()
    db.add(ShowBible(show_id=show_id, prompt_version=version, json=data))
    db.commit()
    return data


def render_bible(bible: dict | None) -> str:
    if not bible:
        return ""
    lines = [f"Premise: {bible.get('premise', '')}", "Characters:"]
    for c in bible.get("characters", []):
        aliases = f" (also: {', '.join(c['aliases'])})" if c.get("aliases") else ""
        lines.append(f"- {c['name']}{aliases}: {c.get('role', '')}. {c.get('relationships', '')}".rstrip())
    twists = bible.get("episode_twists", [])
    if twists:
        lines.append("Main twist per episode:")
        lines.extend(f"- Ep {t['episode']}: {t['twist']}" for t in twists)
    return "\n".join(lines)
