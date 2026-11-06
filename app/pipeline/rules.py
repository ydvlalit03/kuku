"""Stage 3b: rule candidates. Cheap sliding windows that need no API key.

Also provides heuristic hook/cliffhanger/standalone scores, used as the judge in rule-only
runs and as a fallback when the LLM judge fails for an episode.
"""
from __future__ import annotations

import re

from app.pipeline.common import CUT_KINDS, Ev, EpisodeData

INTENSE_EMOTIONS = {
    "furious", "enraged", "rage", "screaming", "shouting", "yelling", "horrified", "shocked", "terrified",
    "desperate", "sobbing", "hysterical", "vicious", "menacing", "threatening", "deadly", "outraged",
    "panicked", "devastated", "venomous", "cruel", "seething", "livid", "pleading", "begging",
    "breaking", "stunned", "accusing", "explosive", "dangerous", "anguished", "trembling", "contemptuous",
}
SHOCK_WORDS = {
    "dead", "die", "kill", "murder", "pregnant", "betray", "liar", "lie", "secret", "divorce", "never",
    "slap", "blood", "poison", "traitor", "duke", "married", "wife", "husband", "baby", "truth", "monster",
    "who", "how dare", "get out", "you're not", "stop",
}
PHYSICAL = {
    "slap", "slaps", "shove", "shoves", "grab", "grabs", "collapse", "collapses", "falls", "punch",
    "punches", "throws", "strikes", "kiss", "kisses", "seizes", "drags", "draws", "sword", "knife",
    "gun", "blood", "faints", "pushes", "lunges", "chokes", "tears", "rips", "kneels", "crashes",
}
RESOLVED = {"smiles", "laughs", "hug", "hugs", "relieved", "relief", "embrace", "embraces", "peaceful", "content"}

WORD_RE = re.compile(r"[a-z']+")


def _words(text: str) -> set[str]:
    return set(WORD_RE.findall(text.lower()))


def _event_intensity(e: Ev) -> float:
    """0..3 signal strength of a single event."""
    score = 0.0
    words = _words(e.text)
    low = e.text.lower()
    if e.emotion and _words(e.emotion) & INTENSE_EMOTIONS:
        score += 1.2
    if words & PHYSICAL and e.kind in ("action", "sfx"):
        score += 1.2
    if words & SHOCK_WORDS or any(p in low for p in ("how dare", "get out", "you're not")):
        score += 0.6
    if e.kind == "sfx":
        score += 0.6
    if "!" in e.text:
        score += 0.3
    return min(score, 3.0)


def heuristic_scores(events: list[Ev], ep: EpisodeData, start_s: float, end_s: float) -> dict:
    """Heuristic hook / cliffhanger / standalone scores (0..10) for a clip span inside one episode."""
    hook_evs = [e for e in events if e.start_s < start_s + 3.0]
    tail_evs = [e for e in events if e.end_s > end_s - 4.0] or events[-1:]
    cut_evs = [e for e in events if e.kind in CUT_KINDS]
    last = cut_evs[-1] if cut_evs else events[-1]

    hook = 3.0 + 2.0 * max((_event_intensity(e) for e in hook_evs), default=0.0)
    if hook_evs and hook_evs[0].kind == "dialogue" and hook_evs[0].text.endswith("?"):
        hook += 0.5

    cliff = 3.0 + 1.5 * max((_event_intensity(e) for e in tail_evs), default=0.0)
    if last.kind == "dialogue" and last.text.rstrip().endswith(("?", "!", "...", "…", "—", "-")):
        cliff += 1.0
    if any(e.kind == "sfx" for e in tail_evs):
        cliff += 0.8
    if ep.duration_s and end_s >= ep.duration_s - 12.0:
        cliff += 1.2  # writers place cliffhangers at the episode end
    resolved = bool(_words(last.text) & RESOLVED)
    if resolved:
        cliff -= 2.0

    speakers = {e.speaker for e in events if e.kind == "dialogue" and e.speaker}
    standalone = 7.0 - max(0, len(speakers) - 3) * 0.7
    if ep.number == 1:
        standalone += 1.0

    clamp = lambda x: round(max(0.0, min(10.0, x)), 1)  # noqa: E731
    tags = []
    if resolved:
        tags.append("resolved_ending")
    if hook < 5:
        tags.append("weak_hook")
    if standalone < 5:
        tags.append("needs_context")
    first_line = next((e for e in events if e.kind == "dialogue"), events[0])
    return {
        "hook_s": clamp(hook), "cliff_s": clamp(cliff), "stand_s": clamp(standalone),
        "hook": _describe(hook_evs[0] if hook_evs else first_line),
        "cliffhanger": _describe(last),
        "why": "Rule-based pick: strong emotion/action signals at the open and an unresolved cut.",
        "weakness": "Scored by keyword heuristics, not by reading the scene.",
        "failure_tags": tags,
    }


def _describe(e: Ev) -> str:
    if e.kind == "dialogue":
        return f'{e.speaker}: "{e.text}"'
    return e.text


def rule_windows(ep: EpisodeData, min_s: float, max_s: float, top_k: int) -> list[dict]:
    """Top-k non-overlapping 20–60 s windows that start and end on dialogue/action boundaries."""
    cuts = sorted([e for e in ep.events if e.kind in CUT_KINDS], key=lambda e: (e.start_s, e.seq))
    scored = []
    for i, a in enumerate(cuts):
        for b in cuts[i:]:
            dur = b.end_s - a.start_s
            if dur < min_s:
                continue
            if dur > max_s:
                break
            evs = ep.events_between(a.start_s, b.end_s)
            sc = heuristic_scores(evs, ep, a.start_s, b.end_s)
            total = 0.4 * sc["hook_s"] + 0.4 * sc["cliff_s"] + 0.2 * sc["stand_s"]
            scored.append((total, a, b, sc))
    scored.sort(key=lambda t: -t[0])
    picked: list[tuple] = []
    for total, a, b, sc in scored:
        if any(a.start_s < pb.end_s and pa.start_s < b.end_s for _, pa, pb, _ in picked):
            continue
        picked.append((total, a, b, sc))
        if len(picked) >= top_k:
            break
    return [
        {
            "segments": [{"episode": ep.number, "start_event_id": a.event_id, "end_event_id": b.event_id}],
            "meta": {"rule_score": round(total, 2), "hook_note": sc["hook"], "cliffhanger_note": sc["cliffhanger"]},
        }
        for total, a, b, sc in picked
    ]
