"""Stages 2–3: find highlight moments, then choose each promo's opening and ending.

Split the way human promo editors work (and as DramaAD/HIVE, EMNLP 2025, found works better than
asking for a whole clip in one shot):
  highlights  — one LLM call per episode scores short beats against the show's rulebook;
  boundaries  — code lists every opening/ending event that can make a 20–60 s clip around a
                highlight; one LLM call per episode picks the best ones; code builds the clip.
The LLM only ever returns event IDs.
"""
from __future__ import annotations

from pathlib import Path

from app.llm.client import LLMClient
from app.llm.schemas import BoundariesOut, HighlightsOut
from app.pipeline.common import CUT_KINDS, EpisodeData, Ev, render_transcript

RULEBOOK_DIR = Path(__file__).resolve().parents[2] / "prompts" / "rulebooks"
AUDIENCES = ("female_lead", "male_lead", "general")


def rulebook(audience: str | None) -> tuple[str, str]:
    """(audience used, rulebook text). Unknown audiences fall back to the general rulebook."""
    a = (audience or "").strip().lower()
    a = a if a in AUDIENCES else "general"
    return a, (RULEBOOK_DIR / f"{a}.md").read_text(encoding="utf-8").strip()


def detect_highlights(client: LLMClient, ep: EpisodeData, bible_text: str, rulebook_text: str, version: str,
                      *, max_moments: int, max_core_s: float, run_id: int | None = None) -> list[dict]:
    variables = {
        "show_bible": bible_text, "rulebook": rulebook_text, "episode_number": ep.number,
        "logline": ep.logline, "duration_s": ep.duration_s, "max_moments": max_moments,
        "episode_transcript": render_transcript(ep.events),
    }
    out: HighlightsOut = client.generate("highlights", version, variables, HighlightsOut, run_id=run_id)
    moments, seen = [], set()
    for m in out.moments:
        a, b = ep.by_id.get(m.start_event_id.strip()), ep.by_id.get(m.end_event_id.strip())
        if a is None or b is None:
            continue
        if b.start_s < a.start_s:
            a, b = b, a
        if b.end_s - a.start_s > max_core_s or (a.event_id, b.event_id) in seen:
            continue
        seen.add((a.event_id, b.event_id))
        moments.append({"start_event_id": a.event_id, "end_event_id": b.event_id, "rule": m.rule.strip(),
                        "reason": m.reason.strip(), "points": m.points,
                        "start_s": a.start_s, "end_s": max(a.end_s, b.end_s)})
        if len(moments) >= max_moments:
            break
    moments.sort(key=lambda m: -m["points"])
    return moments


def boundary_options(ep: EpisodeData, hl: dict, min_s: float, max_s: float) -> tuple[list[Ev], list[Ev]]:
    """Events that can open / end a min_s–max_s clip which fully contains the highlight."""
    cuts = sorted([e for e in ep.events if e.kind in CUT_KINDS], key=lambda e: (e.start_s, e.seq))
    hs, he = hl["start_s"], hl["end_s"]
    opens = [e for e in cuts if he - max_s <= e.start_s <= hs]
    ends = [e for e in cuts if he <= e.end_s <= hs + max_s and e.start_s >= hs]
    # keep only options that pair with at least one partner inside the duration limits
    opens = [o for o in opens if any(min_s <= x.end_s - o.start_s <= max_s for x in ends)]
    ends = [x for x in ends if any(min_s <= x.end_s - o.start_s <= max_s for o in opens)]
    return opens, ends


def choose_boundaries(client: LLMClient, ep: EpisodeData, highlights: list[dict], bible_text: str, version: str,
                      *, min_s: float, max_s: float, run_id: int | None = None) -> list[dict]:
    """Returns proposals {"segments": [...], "meta": {...}}, at most one per highlight."""
    items = []
    for i, hl in enumerate(highlights, start=1):
        opens, ends = boundary_options(ep, hl, min_s, max_s)
        if opens and ends:
            items.append({"highlight_id": f"H{i}", **hl, "open_ids": [e.event_id for e in opens],
                          "end_ids": [e.event_id for e in ends], "_opens": opens, "_ends": ends})
    if not items:
        return []
    variables = {
        "show_bible": bible_text, "episode_number": ep.number, "min_s": min_s, "max_s": max_s,
        "episode_transcript": render_transcript(ep.events),
        "highlights": [{k: v for k, v in it.items() if not k.startswith("_")} for it in items],
    }
    out: BoundariesOut = client.generate("boundaries", version, variables, BoundariesOut, run_id=run_id)
    picks = {p.highlight_id.strip().upper(): p for p in out.picks}
    proposals = []
    for it in items:
        p = picks.get(it["highlight_id"])
        if p is None:
            continue
        open_ok = {e.event_id: e for e in it["_opens"]}
        end_ok = {e.event_id: e for e in it["_ends"]}
        openings = [open_ok[x.strip()] for x in p.openings if x.strip() in open_ok]
        endings = [end_ok[x.strip()] for x in p.endings if x.strip() in end_ok]
        pair, adjusted = _best_pair(openings, endings, min_s, max_s), False
        if pair is None and openings and endings:
            pair, adjusted = _nearest_fit(openings[0], endings[0], it["_ends"], min_s, max_s), True
        if pair is None:
            continue
        o, e = pair
        proposals.append({
            "segments": [{"episode": ep.number, "start_event_id": o.event_id, "end_event_id": e.event_id}],
            "meta": {"highlight": {k: it[k] for k in ("start_event_id", "end_event_id", "rule", "reason", "points")},
                     "opening_reason": p.opening_reason.strip(), "ending_reason": p.ending_reason.strip(),
                     "opening_rank": openings.index(o) + 1,
                     "ending_rank": endings.index(e) + 1 if e in endings else None,
                     "ending_adjusted": adjusted},
        })
    return proposals


def _best_pair(openings: list[Ev], endings: list[Ev], min_s: float, max_s: float) -> tuple[Ev, Ev] | None:
    """The LLM's highest-ranked opening/ending pair that fits the duration limits."""
    pairs = [(i + j, i, o, e) for i, o in enumerate(openings) for j, e in enumerate(endings)
             if min_s <= e.end_s - o.start_s <= max_s]
    if not pairs:
        return None
    _, _, o, e = min(pairs, key=lambda t: (t[0], t[1]))
    return o, e


def _nearest_fit(opening: Ev, wanted_end: Ev, allowed_ends: list[Ev], min_s: float, max_s: float):
    """None of the LLM's pairs fit 20–60 s: keep its best opening and take the allowed ending closest
    in time to its best ending. Marked `ending_adjusted` on the candidate."""
    fits = [e for e in allowed_ends if min_s <= e.end_s - opening.start_s <= max_s]
    if not fits:
        return None
    return opening, min(fits, key=lambda e: abs(e.end_s - wanted_end.end_s))
