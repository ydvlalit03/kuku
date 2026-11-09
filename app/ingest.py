"""Parse uploaded episode files and store a show with its episodes and events."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import Episode, Event, Show, ShowBible
from app.pipeline.parser import parse_show

MAX_FILES = 500


def read_upload(filename: str, data: bytes) -> dict[str, str]:
    """A .zip expands to its .txt members; a .txt is taken as is."""
    if filename.lower().endswith(".zip"):
        out = {}
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                name = info.filename
                if info.is_dir() or "__MACOSX" in name or Path(name).name.startswith("._"):
                    continue
                if name.lower().endswith(".txt"):
                    out[Path(name).name] = zf.read(info).decode("utf-8-sig", errors="replace")
                if len(out) > MAX_FILES:
                    raise ValueError(f"zip holds more than {MAX_FILES} .txt files")
        return out
    if filename.lower().endswith(".txt"):
        return {Path(filename).name: data.decode("utf-8-sig", errors="replace")}
    raise ValueError(f"unsupported file type: {filename} (upload .txt or .zip)")


def ingest_show(db: Session, name: str, files: dict[str, str]) -> Show:
    episodes, warnings = parse_show(files)
    if not episodes:
        raise ValueError("no episodes could be parsed")
    show = Show(name=name, parse_warnings=warnings)
    db.add(show)
    db.flush()
    for pe in episodes:
        _add_episode(db, show.id, pe)
    db.commit()
    return show


def _add_episode(db: Session, show_id: int, pe) -> None:
    ep = Episode(show_id=show_id, number=pe.number, logline=pe.logline, continuity=pe.continuity,
                 duration_s=pe.duration_s)
    db.add(ep)
    db.flush()
    db.add_all([Event(event_id=e.event_id, episode_id=ep.id, seq=e.seq, kind=e.kind, speaker=e.speaker,
                      emotion=e.emotion, start_s=e.start_s, end_s=e.end_s, text=e.text, scene=e.scene)
                for e in pe.events])


def add_episodes(db: Session, show: Show, files: dict[str, str], replace: bool = False) -> dict:
    """Add episodes to an existing show. An episode number that already exists is skipped, or replaced
    when replace=True. The show bible is dropped, since it summarises every episode and is now stale."""
    episodes, warnings = parse_show(files)
    if not episodes:
        raise ValueError("no episodes could be parsed")
    existing = {e.number: e for e in db.scalars(select(Episode).where(Episode.show_id == show.id)).all()}
    added, replaced, skipped = [], [], []
    for pe in episodes:
        old = existing.get(pe.number)
        if old is not None and not replace:
            skipped.append(pe.number)
            warnings.append(f"episode {pe.number} already exists, skipped (tick 'replace' to overwrite)")
            continue
        if old is not None:
            db.delete(old)
            db.flush()
            replaced.append(pe.number)
        else:
            added.append(pe.number)
        _add_episode(db, show.id, pe)
    if added or replaced:
        db.execute(delete(ShowBible).where(ShowBible.show_id == show.id))
    show.parse_warnings = list(show.parse_warnings or []) + warnings
    db.commit()
    return {"added": added, "replaced": replaced, "skipped": skipped, "warnings": warnings}


def load_dir(path: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8-sig") for p in sorted(path.glob("*.txt"))}
