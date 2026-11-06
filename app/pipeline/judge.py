"""Stage 5: judge — one LLM call per episode scores all of its valid clips.
Rule-only runs (and LLM failures) fall back to heuristic scores from rules.py."""
from __future__ import annotations

from app.llm.client import LLMClient
from app.llm.schemas import JudgeOut
from app.pipeline.common import EpisodeData, render_transcript
from app.pipeline.rules import heuristic_scores


def clip_events(segments: list[dict], show: dict[int, EpisodeData]):
    evs = []
    for s in segments:
        evs.extend(show[s["episode"]].events_between(s["start_s"], s["end_s"]))
    return evs


def clip_transcript(segments: list[dict], show: dict[int, EpisodeData]) -> str:
    parts = []
    for s in segments:
        evs = show[s["episode"]].events_between(s["start_s"], s["end_s"])
        if len(segments) > 1:
            parts.append(f"[episode {s['episode']}]")
        parts.append(render_transcript(evs))
    return "\n".join(parts)


def heuristic_judgment(segments: list[dict], show: dict[int, EpisodeData]) -> dict:
    first, last = segments[0], segments[-1]
    evs = clip_events(segments, show)
    if not evs:
        return {"hook_s": 0, "cliff_s": 0, "stand_s": 0, "hook": "", "cliffhanger": "", "why": "",
                "weakness": "empty clip", "failure_tags": ["weak_hook"]}
    return heuristic_scores(evs, show[last["episode"]], first["start_s"], last["end_s"])


def judge_episode(client: LLMClient, episode_number: int, clips: list[tuple[int, list[dict], float]],
                  show: dict[int, EpisodeData], bible_text: str, version: str,
                  run_id: int | None = None) -> dict[int, dict]:
    """clips: (candidate_id, segments, duration_s). Returns {candidate_id: judgment dict}."""
    variables = {
        "show_bible": bible_text,
        "episode_number": episode_number,
        # Positional clip IDs (not DB ids) keep the prompt identical across runs, so re-runs hit the cache.
        "clips": [{"clip_id": f"clip{i}", "duration_s": dur, "transcript": clip_transcript(segs, show)}
                  for i, (_, segs, dur) in enumerate(clips, start=1)],
    }
    out: JudgeOut = client.generate("judge", version, variables, JudgeOut, run_id=run_id)
    by_id = {j.clip_id.strip().lower(): j for j in out.judgments}
    result: dict[int, dict] = {}
    for i, (cid, segs, _) in enumerate(clips, start=1):
        j = by_id.get(f"clip{i}")
        if j is None:
            h = heuristic_judgment(segs, show)
            h["judged_by"] = "heuristic_fallback"
            result[cid] = h
            continue
        result[cid] = {
            "hook_s": j.hook_score, "cliff_s": j.cliffhanger_score, "stand_s": j.standalone_score,
            "hook": j.hook, "cliffhanger": j.cliffhanger, "why": j.why, "weakness": j.weakness,
            "failure_tags": list(dict.fromkeys(j.failure_tags)), "judged_by": "llm",
        }
    return result
