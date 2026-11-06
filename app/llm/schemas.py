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
