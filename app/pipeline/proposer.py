"""Stage 3a: LLM proposer — one call per episode, returns event-ID ranges only."""
from __future__ import annotations

from app.llm.client import LLMClient
from app.llm.schemas import ProposerOut
from app.pipeline.common import EpisodeData, render_transcript


def propose_episode(client: LLMClient, ep: EpisodeData, bible_text: str, version: str, *, min_s: float,
                    max_s: float, max_proposals: int, run_id: int | None = None) -> list[dict]:
    variables = {
        "show_bible": bible_text,
        "episode_number": ep.number,
        "logline": ep.logline,
        "duration_s": ep.duration_s,
        "episode_transcript": render_transcript(ep.events),  # camera lines dropped to save tokens
        "min_s": min_s,
        "max_s": max_s,
        "max_proposals": max_proposals,
    }
    out: ProposerOut = client.generate("proposer", version, variables, ProposerOut, run_id=run_id)
    proposals = []
    for p in out.proposals[:max_proposals]:
        segs = [{"episode": ep.number, "start_event_id": s.start_event_id.strip(),
                 "end_event_id": s.end_event_id.strip()} for s in p.segments]
        proposals.append({"segments": segs, "meta": {"hook_note": p.hook_note, "cliffhanger_note": p.cliffhanger_note}})
    return proposals
