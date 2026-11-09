"""SQLAlchemy 2.0 models. One table per PRD entity; JSON columns hold lists/dicts."""
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Show(Base):
    __tablename__ = "shows"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    parse_warnings: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    episodes: Mapped[list["Episode"]] = relationship(
        back_populates="show", cascade="all, delete-orphan", order_by="Episode.number"
    )


class Episode(Base):
    __tablename__ = "episodes"
    __table_args__ = (UniqueConstraint("show_id", "number"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    show_id: Mapped[int] = mapped_column(ForeignKey("shows.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    logline: Mapped[str] = mapped_column(Text, default="")
    continuity: Mapped[str] = mapped_column(Text, default="")
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)

    show: Mapped[Show] = relationship(back_populates="episodes")
    events: Mapped[list["Event"]] = relationship(
        back_populates="episode", cascade="all, delete-orphan", order_by="Event.seq"
    )


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (UniqueConstraint("episode_id", "event_id"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    event_id: Mapped[str] = mapped_column(String(16), index=True)  # e.g. E01-041
    episode_id: Mapped[int] = mapped_column(ForeignKey("episodes.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16))  # dialogue | action | camera | sfx
    speaker: Mapped[str | None] = mapped_column(String(120), nullable=True)
    emotion: Mapped[str | None] = mapped_column(String(200), nullable=True)
    start_s: Mapped[float] = mapped_column(Float)
    end_s: Mapped[float] = mapped_column(Float)
    text: Mapped[str] = mapped_column(Text, default="")
    scene: Mapped[str | None] = mapped_column(String(200), nullable=True)

    episode: Mapped[Episode] = relationship(back_populates="events")


class ShowBible(Base):
    __tablename__ = "show_bibles"
    __table_args__ = (UniqueConstraint("show_id", "prompt_version"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    show_id: Mapped[int] = mapped_column(ForeignKey("shows.id", ondelete="CASCADE"), index=True)
    prompt_version: Mapped[str] = mapped_column(String(32))
    json: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    show_id: Mapped[int] = mapped_column(ForeignKey("shows.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|done|failed|interrupted
    stage: Mapped[str | None] = mapped_column(String(32), nullable=True)  # last finished stage
    progress: Mapped[dict] = mapped_column(JSON, default=dict)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    prompt_versions: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Candidate(Base):
    __tablename__ = "candidates"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    source: Mapped[str] = mapped_column(String(8))  # llm | rule
    episode: Mapped[int] = mapped_column(Integer)  # episode of the first segment
    # list of {episode, start_event_id, end_event_id, start_s, end_s}
    segments_json: Mapped[list] = mapped_column(JSON)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="proposed")  # proposed|valid|rejected
    reject_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # proposer notes (hook/cliffhanger) or rule signals
    meta_json: Mapped[dict] = mapped_column(JSON, default=dict)

    judgment: Mapped["Judgment | None"] = relationship(
        back_populates="candidate", cascade="all, delete-orphan", uselist=False
    )


class Judgment(Base):
    __tablename__ = "judgments"
    id: Mapped[int] = mapped_column(primary_key=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), unique=True, index=True
    )
    hook_s: Mapped[float] = mapped_column(Float)
    cliff_s: Mapped[float] = mapped_column(Float)
    stand_s: Mapped[float] = mapped_column(Float)
    hook: Mapped[str] = mapped_column(Text, default="")
    cliffhanger: Mapped[str] = mapped_column(Text, default="")
    why: Mapped[str] = mapped_column(Text, default="")
    weakness: Mapped[str] = mapped_column(Text, default="")
    failure_tags: Mapped[list] = mapped_column(JSON, default=list)
    judged_by: Mapped[str] = mapped_column(String(24), default="llm")  # llm (older runs: heuristic*)
    # judge v2: per-parameter evidence/reasoning/confidence, evidence checks, trope, spoiler, signal bonus
    detail_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    candidate: Mapped[Candidate] = relationship(back_populates="judgment")


class Promo(Base):
    __tablename__ = "promos"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"))
    rank: Mapped[int] = mapped_column(Integer)
    final_score: Mapped[float] = mapped_column(Float)
    rank_reason: Mapped[str] = mapped_column(Text, default="")

    candidate: Mapped[Candidate] = relationship()


class Label(Base):
    __tablename__ = "labels"
    id: Mapped[int] = mapped_column(primary_key=True)
    show_id: Mapped[int] = mapped_column(ForeignKey("shows.id", ondelete="CASCADE"), index=True)
    segments_json: Mapped[list] = mapped_column(JSON)
    label: Mapped[str] = mapped_column(String(8))  # gold | good | bad
    failure_tag: Mapped[str | None] = mapped_column(String(32), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class LLMCache(Base):
    __tablename__ = "llm_cache"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    task: Mapped[str] = mapped_column(String(32))
    prompt_version: Mapped[str] = mapped_column(String(32))
    response_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class LLMCall(Base):
    __tablename__ = "llm_calls"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    task: Mapped[str] = mapped_column(String(32))
    prompt_version: Mapped[str] = mapped_column(String(32))
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_out: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(24))  # ok | cache_hit | invalid_json | error
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    key_slot: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 1-based key index, never the key
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class LLMProvider(Base):
    """Model/provider settings edited from the Settings page. One row per provider kind; at most one
    is active. API keys are stored Fernet-encrypted (app/secrets.py); only masks leave the server."""
    __tablename__ = "llm_providers"
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(24), unique=True)  # gemini | huggingface | openai
    label: Mapped[str] = mapped_column(String(64), default="")  # e.g. "Kuku model"
    base_url: Mapped[str] = mapped_column(Text, default="")
    models: Mapped[list] = mapped_column(JSON, default=list)  # fallback order
    json_mode: Mapped[str] = mapped_column(String(16), default="schema")
    keys: Mapped[list] = mapped_column(JSON, default=list)  # [{"id", "enc", "mask", "added_at"}]
    active: Mapped[bool] = mapped_column(default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
