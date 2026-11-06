"""Shared in-memory view of a show's events, used by every pipeline stage."""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Episode, Event
from app.pipeline.parser import fmt_ts

CUT_KINDS = ("dialogue", "action")  # clips start and end on these boundaries
EPS = 1e-6


@dataclass
class Ev:
    event_id: str
    seq: int
    kind: str
    speaker: str | None
    emotion: str | None
    start_s: float
    end_s: float
    text: str
    scene: str | None = None


@dataclass
class EpisodeData:
    number: int
    logline: str
    continuity: str
    duration_s: float
    events: list[Ev]  # file order
    by_id: dict[str, Ev] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_id = {e.event_id: e for e in self.events}

    @property
    def dialogues(self) -> list[Ev]:
        return [e for e in self.events if e.kind == "dialogue"]

    def events_between(self, start_s: float, end_s: float, include_camera: bool = False) -> list[Ev]:
        out = [e for e in self.events if e.start_s >= start_s - EPS and e.start_s < end_s - EPS]
        if not include_camera:
            out = [e for e in out if e.kind != "camera"]
        return sorted(out, key=lambda e: (e.start_s, e.seq))


def load_show(db: Session, show_id: int, episodes: list[int] | None = None) -> dict[int, EpisodeData]:
    q = select(Episode).where(Episode.show_id == show_id).order_by(Episode.number)
    if episodes:
        q = q.where(Episode.number.in_(episodes))
    out: dict[int, EpisodeData] = {}
    for ep in db.scalars(q):
        evs = db.scalars(select(Event).where(Event.episode_id == ep.id).order_by(Event.seq)).all()
        out[ep.number] = EpisodeData(
            number=ep.number, logline=ep.logline, continuity=ep.continuity, duration_s=ep.duration_s,
            events=[Ev(e.event_id, e.seq, e.kind, e.speaker, e.emotion, e.start_s, e.end_s, e.text, e.scene)
                    for e in evs],
        )
    return out


def render_event(e: Ev) -> str:
    """One transcript line: E01-041 [00:33.8] JULIANA (Shaken): "Gerald?" """
    ts = fmt_ts(e.start_s)
    if e.kind == "dialogue":
        emo = f" ({e.emotion})" if e.emotion else ""
        return f'{e.event_id} [{ts}] {e.speaker}{emo}: "{e.text}"'
    label = {"action": "ACTION", "sfx": "SOUND FX", "camera": "CAMERA"}[e.kind]
    return f"{e.event_id} [{ts}] {label}: {e.text}"


def render_transcript(events: list[Ev], include_camera: bool = False) -> str:
    return "\n".join(render_event(e) for e in events if include_camera or e.kind != "camera")


def segments_overlap_s(a: list[dict], b: list[dict]) -> float:
    total = 0.0
    for sa in a:
        for sb in b:
            if sa["episode"] == sb["episode"]:
                total += max(0.0, min(sa["end_s"], sb["end_s"]) - max(sa["start_s"], sb["start_s"]))
    return total


def segments_duration(segs: list[dict]) -> float:
    return round(sum(s["end_s"] - s["start_s"] for s in segs), 2)


def overlap_ratio(a: list[dict], b: list[dict]) -> float:
    """Overlap as a share of the shorter clip (0..1)."""
    shorter = min(segments_duration(a), segments_duration(b))
    return segments_overlap_s(a, b) / shorter if shorter > 0 else 0.0
