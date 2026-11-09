"""Stage 5: judge v2 — one LLM call per episode scores all of its valid clips.

For each of hook, cliffhanger and standalone the judge returns evidence (an event ID), reasoning,
a 0–10 score and a confidence. Code then checks the evidence: hook evidence must start in the
clip's first 3 seconds and cliffhanger evidence must be near the cut. A score whose evidence fails
the check is capped (EVIDENCE_CAP), because the brief defines the hook and cliffhanger by position.
"""
from __future__ import annotations

from app.llm.client import LLMClient
from app.llm.schemas import JudgeV2Out
from app.pipeline.common import EpisodeData, render_event

HOOK_WINDOW_S = 3.0
CLIFF_WINDOW_S = 8.0
EVIDENCE_CAP = 5.0


def clip_transcript(segments: list[dict], show: dict[int, EpisodeData]) -> str:
    """Event lines with time from the clip's start, e.g. `E05-012 [+2.4s] JULIANA (Cold): "..."`."""
    parts, offset = [], 0.0
    for s in segments:
        evs = show[s["episode"]].events_between(s["start_s"], s["end_s"])
        if len(segments) > 1:
            parts.append(f"[episode {s['episode']}]")
        for e in evs:
            line = render_event(e)
            eid, rest = line.split(" ", 1)
            rest = rest.split("] ", 1)[1] if rest.startswith("[") else rest
            parts.append(f"{eid} [+{offset + e.start_s - s['start_s']:.1f}s] {rest}")
        offset += s["end_s"] - s["start_s"]
    return "\n".join(parts)


def evidence_checks(segments: list[dict], show: dict[int, EpisodeData], hook_id: str, cliff_id: str) -> dict:
    first, last = segments[0], segments[-1]
    ids_in_clip = {e.event_id for s in segments for e in show[s["episode"]].events_between(s["start_s"], s["end_s"])}
    h = show[first["episode"]].by_id.get(hook_id)
    c = show[last["episode"]].by_id.get(cliff_id)
    return {
        "hook_in_open": bool(h and hook_id in ids_in_clip and h.start_s < first["start_s"] + HOOK_WINDOW_S),
        "cliff_at_cut": bool(c and cliff_id in ids_in_clip and c.end_s > last["end_s"] - CLIFF_WINDOW_S),
    }


def judge_episode(client: LLMClient, episode_number: int, clips: list[tuple[int, list[dict], float]],
                  show: dict[int, EpisodeData], bible_text: str, version: str,
                  run_id: int | None = None) -> dict[int, dict]:
    """clips: (candidate_id, segments, duration_s). Returns {candidate_id: Judgment kwargs}.
    Clips the reply leaves out are missing from the result (they stay unjudged)."""
    variables = {
        "show_bible": bible_text,
        "episode_number": episode_number,
        # Positional clip IDs (not DB ids) keep the prompt identical across runs, so re-runs hit the cache.
        "clips": [{"clip_id": f"clip{i}", "duration_s": dur, "transcript": clip_transcript(segs, show)}
                  for i, (_, segs, dur) in enumerate(clips, start=1)],
    }
    out: JudgeV2Out = client.generate("judge", version, variables, JudgeV2Out, run_id=run_id)
    by_id = {j.clip_id.strip().lower(): j for j in out.judgments}
    result: dict[int, dict] = {}
    for i, (cid, segs, _) in enumerate(clips, start=1):
        j = by_id.get(f"clip{i}")
        if j is None:
            continue
        checks = evidence_checks(segs, show, j.hook.evidence_event_id.strip(),
                                 j.cliffhanger.evidence_event_id.strip())
        hook_s = j.hook.score if checks["hook_in_open"] else min(j.hook.score, EVIDENCE_CAP)
        cliff_s = j.cliffhanger.score if checks["cliff_at_cut"] else min(j.cliffhanger.score, EVIDENCE_CAP)
        tags = list(dict.fromkeys(j.failure_tags))
        if not checks["hook_in_open"]:
            tags.append("hook_not_in_open")
        if not checks["cliff_at_cut"]:
            tags.append("cliff_not_at_cut")
        detail = {
            dim: {"evidence": d.evidence_event_id.strip(), "reasoning": d.reasoning.strip(),
                  "llm_score": d.score, "confidence": d.confidence}
            for dim, d in (("hook", j.hook), ("cliffhanger", j.cliffhanger), ("standalone", j.standalone))
        }
        detail.update({"checks": checks, "trope": j.trope.strip(), "spoiler": j.spoiler.strip().lower()})
        result[cid] = {
            "hook_s": hook_s, "cliff_s": cliff_s, "stand_s": j.standalone.score,
            "hook": j.hook_line.strip(), "cliffhanger": j.cliffhanger_line.strip(), "why": j.why.strip(),
            "weakness": j.weakness.strip(), "failure_tags": tags, "judged_by": "llm", "detail_json": detail,
        }
    return result
