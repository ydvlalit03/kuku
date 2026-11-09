"""Pydantic schemas for every LLM output. Kept simple (no numeric constraints) so they also work
as Gemini response schemas; scores are clamped in validators instead."""
from typing import Literal

from pydantic import BaseModel, field_validator

FailureTag = Literal["resolved_ending", "needs_context", "weak_hook", "long_setup", "duplicate_moment"]
FAILURE_TAGS: tuple[str, ...] = ("resolved_ending", "needs_context", "weak_hook", "long_setup", "duplicate_moment")


class Character(BaseModel):
    name: str
    aliases: list[str]
    role: str
    relationships: str


class EpisodeTwist(BaseModel):
    episode: int
    twist: str


class ShowBibleOut(BaseModel):
    premise: str
    characters: list[Character]
    episode_twists: list[EpisodeTwist]


class SegmentRef(BaseModel):
    start_event_id: str
    end_event_id: str


class Proposal(BaseModel):
    segments: list[SegmentRef]
    hook_note: str
    cliffhanger_note: str


class ProposerOut(BaseModel):
    proposals: list[Proposal]


class ClipJudgment(BaseModel):
    clip_id: str
    hook_score: float
    cliffhanger_score: float
    standalone_score: float
    hook: str
    cliffhanger: str
    why: str
    weakness: str
    failure_tags: list[FailureTag]

    @field_validator("hook_score", "cliffhanger_score", "standalone_score")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(10.0, float(v)))


class JudgeOut(BaseModel):
    judgments: list[ClipJudgment]


class RankReason(BaseModel):
    rank: int
    reason: str


class RankReasonOut(BaseModel):
    reasons: list[RankReason]


# --- v2 pipeline: highlights -> boundaries -> judge v2 (see docs in prompts/) ------------------

class ShowBibleV2Out(BaseModel):
    premise: str
    audience: str  # female_lead | male_lead | general; picks the highlight rulebook
    characters: list[Character]
    episode_twists: list[EpisodeTwist]


class Moment(BaseModel):
    start_event_id: str
    end_event_id: str
    rule: str
    reason: str
    points: float

    @field_validator("points")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(10.0, float(v)))


class HighlightsOut(BaseModel):
    moments: list[Moment]


class BoundaryPick(BaseModel):
    highlight_id: str
    openings: list[str]  # event IDs, best first
    opening_reason: str
    endings: list[str]  # event IDs, best first
    ending_reason: str


class BoundariesOut(BaseModel):
    picks: list[BoundaryPick]


class DimJudgment(BaseModel):
    evidence_event_id: str
    reasoning: str
    score: float
    confidence: str  # low | medium | high

    @field_validator("score")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(10.0, float(v)))

    @field_validator("confidence")
    @classmethod
    def _conf(cls, v: str) -> str:
        v = (v or "").strip().lower()
        return v if v in ("low", "medium", "high") else "medium"


class ClipJudgmentV2(BaseModel):
    clip_id: str
    hook: DimJudgment
    cliffhanger: DimJudgment
    standalone: DimJudgment
    hook_line: str
    cliffhanger_line: str
    why: str
    weakness: str
    trope: str
    spoiler: str  # low | medium | high: how much of a major twist the clip gives away
    failure_tags: list[FailureTag]


class JudgeV2Out(BaseModel):
    judgments: list[ClipJudgmentV2]
