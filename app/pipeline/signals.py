"""Deterministic script signals that add a small bonus to an LLM-judged clip.

Candidates come only from the LLM. These keyword checks (a slap in the opening, an unresolved last
line, a sound cue at the cut) can only nudge the final score by a few tenths, so they break ties
between similar clips without overriding the judge. Every point awarded is listed in `reasons`.
"""
from __future__ import annotations

import re

from app.pipeline.common import CUT_KINDS, Ev, EpisodeData

HOOK_WINDOW_S = 3.0
TAIL_WINDOW_S = 4.0

PHYSICAL = {
    "slap", "slaps", "slapped", "shove", "shoves", "grab", "grabs", "punch", "punches", "strikes", "drags",
    "seizes", "lunges", "chokes", "throws", "pushes", "collapses", "faints", "sword", "knife", "gun", "blood",
}
SHOCK = {"dead", "die", "kill", "murder", "pregnant", "poison", "poisoned", "betray", "betrayed", "liar",
         "secret", "divorce", "traitor", "monster", "truth"}
SHOCK_PHRASES = ("how dare", "get out", "you're not", "you are not", "who are you")
INTENSE_EMOTIONS = {
    "furious", "enraged", "screaming", "shouting", "horrified", "shocked", "terrified", "desperate", "sobbing",
    "hysterical", "menacing", "threatening", "outraged", "panicked", "devastated", "venomous", "seething",
    "livid", "stunned", "accusing", "anguished", "trembling", "contemptuous", "cold", "icy",
}
RESOLVED = {"smiles", "laughs", "hug", "hugs", "relieved", "relief", "embrace", "embraces", "peaceful", "content"}
OPEN_ENDINGS = ("?", "!", "...", "…", "—", "-")

# (signal, bonus); the total is clamped to [MIN_TOTAL, MAX_TOTAL] and then scaled by config.
POINTS = {
    "physical_in_hook": 0.3,
    "shock_line_in_hook": 0.15,
    "intense_emotion_in_hook": 0.1,
    "open_last_line": 0.1,
    "sound_cue_at_cut": 0.1,
    "ends_at_episode_end": 0.1,
    "resolved_last_line": -0.3,
}
MAX_TOTAL, MIN_TOTAL = 0.5, -0.3

WORD_RE = re.compile(r"[a-z']+")


def _words(text: str | None) -> set[str]:
    return set(WORD_RE.findall((text or "").lower()))


def clip_events(segments: list[dict], show: dict[int, EpisodeData]) -> list[Ev]:
    evs: list[Ev] = []
    for s in segments:
        evs.extend(show[s["episode"]].events_between(s["start_s"], s["end_s"]))
    return evs


def signal_bonus(segments: list[dict], show: dict[int, EpisodeData], scale: float = 1.0) -> dict:
    """{"bonus": float, "reasons": [signal names]} for a validated clip (segments carry start_s/end_s)."""
    first, last = segments[0], segments[-1]
    ep_first, ep_last = show[first["episode"]], show[last["episode"]]
    head = [e for e in ep_first.events_between(first["start_s"], first["end_s"])
            if e.start_s < first["start_s"] + HOOK_WINDOW_S]
    tail_all = ep_last.events_between(last["start_s"], last["end_s"])
    tail = [e for e in tail_all if e.end_s > last["end_s"] - TAIL_WINDOW_S] or tail_all[-1:]
    cuts = [e for e in tail_all if e.kind in CUT_KINDS]
    last_cut = cuts[-1] if cuts else (tail_all[-1] if tail_all else None)

    hits: list[str] = []
    if any(e.kind in ("action", "sfx") and _words(e.text) & PHYSICAL for e in head):
        hits.append("physical_in_hook")
    if any(e.kind == "dialogue" and (_words(e.text) & SHOCK or any(p in e.text.lower() for p in SHOCK_PHRASES))
           for e in head):
        hits.append("shock_line_in_hook")
    if any(_words(e.emotion) & INTENSE_EMOTIONS for e in head):
        hits.append("intense_emotion_in_hook")
    if last_cut is not None:
        if _words(last_cut.text) & RESOLVED:
            hits.append("resolved_last_line")
        elif last_cut.kind == "dialogue" and last_cut.text.rstrip().endswith(OPEN_ENDINGS):
            hits.append("open_last_line")
    if any(e.kind == "sfx" for e in tail):
        hits.append("sound_cue_at_cut")
    if ep_last.duration_s and last["end_s"] >= ep_last.duration_s - 12.0:
        hits.append("ends_at_episode_end")

    total = max(MIN_TOTAL, min(MAX_TOTAL, sum(POINTS[h] for h in hits)))
    return {"bonus": round(total * scale, 2), "reasons": hits}
