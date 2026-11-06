"""Stage 4: turn event-ID proposals into exact, rule-abiding clips.

Code owns every timestamp: start = start event's start; end = end event's end + pad.
Clips never cut inside a dialogue line and always last min_s..max_s.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.pipeline.common import EPS, EpisodeData, Ev, overlap_ratio, segments_duration


@dataclass
class ValidationResult:
    ok: bool
    segments: list[dict]
    duration_s: float | None = None
    reason: str | None = None


def _inside_dialogue(t: float, dialogues: list[Ev]) -> Ev | None:
    for d in dialogues:
        if d.start_s + EPS < t < d.end_s - EPS:
            return d
    return None


def _padded_end(t: float, ep: EpisodeData, dialogues: list[Ev], pad: float, limit: float) -> float:
    """Add up to `pad` seconds after t without entering the next dialogue line or passing `limit`."""
    nxt = min((d.start_s for d in dialogues if d.start_s >= t - EPS and d.end_s > t + EPS), default=None)
    room = pad
    if nxt is not None:
        room = min(room, max(0.0, nxt - t))
    if ep.duration_s:
        room = min(room, max(0.0, ep.duration_s - t))
    return round(min(t + room, limit), 3) if limit >= t else round(t, 3)


def _end_event_for(t: float, ep: EpisodeData) -> Ev:
    """Latest dialogue/action event whose end is <= t (the line we cut after)."""
    cands = [e for e in ep.events if e.kind in ("dialogue", "action") and e.end_s <= t + EPS]
    return max(cands, key=lambda e: (e.end_s, e.seq)) if cands else ep.events[0]


def validate_single(seg: dict, ep: EpisodeData, min_s: float, max_s: float, pad: float) -> ValidationResult:
    a, b = ep.by_id.get(seg["start_event_id"]), ep.by_id.get(seg["end_event_id"])
    if a is None or b is None:
        missing = seg["start_event_id"] if a is None else seg["end_event_id"]
        return ValidationResult(False, [seg], reason=f"unknown event id {missing}")
    if b.end_s < a.start_s:
        return ValidationResult(False, [seg], reason="end before start")

    dialogues = ep.dialogues
    start = a.start_s
    if d := _inside_dialogue(start, dialogues):
        start = d.start_s  # never start mid-line
    raw_end = b.end_s
    if d := _inside_dialogue(raw_end, dialogues):
        raw_end = d.end_s  # never stop mid-line

    if raw_end - start > max_s:
        # move the end back to the last dialogue end that fits
        fits = [d.end_s for d in dialogues if start + min_s - EPS <= d.end_s <= min(raw_end, start + max_s) + EPS
                and not _inside_dialogue(d.end_s, dialogues)]
        if not fits:
            return ValidationResult(False, [seg], reason=f"too long ({raw_end - start:.1f}s) and no dialogue end fits")
        raw_end = max(fits)
    elif raw_end - start < min_s:
        # extend to the next dialogue end that reaches min length
        fits = [d.end_s for d in dialogues if start + min_s - EPS <= d.end_s <= start + max_s + EPS
                and not _inside_dialogue(d.end_s, dialogues)]
        if not fits:
            return ValidationResult(False, [seg], reason=f"too short ({raw_end - start:.1f}s) and cannot extend")
        raw_end = min(fits)

    end = _padded_end(raw_end, ep, dialogues, pad, start + max_s)
    dur = round(end - start, 2)
    if not (min_s - EPS <= dur <= max_s + EPS):
        return ValidationResult(False, [seg], reason=f"duration {dur}s outside {min_s:.0f}-{max_s:.0f}s")
    start_ev = a if abs(a.start_s - start) < EPS else min(
        (e for e in ep.events if e.kind != "camera" and abs(e.start_s - start) < EPS), key=lambda e: e.seq, default=a)
    end_ev = b if abs(b.end_s - raw_end) < EPS else _end_event_for(raw_end, ep)
    out = {"episode": ep.number, "start_event_id": start_ev.event_id, "end_event_id": end_ev.event_id,
           "start_s": round(start, 3), "end_s": end}
    return ValidationResult(True, [out], duration_s=dur)


def validate_candidate(segments: list[dict], show: dict[int, EpisodeData], min_s: float, max_s: float,
                       pad: float) -> ValidationResult:
    if not segments:
        return ValidationResult(False, segments, reason="no segments")
    if len(segments) == 1:
        seg = segments[0]
        ep = show.get(seg.get("episode"))
        if ep is None:
            return ValidationResult(False, segments, reason=f"unknown episode {seg.get('episode')}")
        return validate_single(seg, ep, min_s, max_s, pad)

    # Stitched promo (v2): map each segment, no per-segment length rule; total must be min..max.
    out = []
    for seg in segments:
        ep = show.get(seg.get("episode"))
        if ep is None:
            return ValidationResult(False, segments, reason=f"unknown episode {seg.get('episode')}")
        r = validate_single(seg, ep, 0.0, max_s, pad)
        if not r.ok:
            return ValidationResult(False, segments, reason=f"segment invalid: {r.reason}")
        out.extend(r.segments)
    dur = segments_duration(out)
    if not (min_s - EPS <= dur <= max_s + EPS):
        return ValidationResult(False, segments, reason=f"stitched duration {dur}s outside {min_s:.0f}-{max_s:.0f}s")
    return ValidationResult(True, out, duration_s=dur)


def dedupe(items: list[tuple[int, list[dict]]], threshold: float = 0.5) -> dict[int, int]:
    """Given (id, segments) in priority order, return {dropped_id: kept_id} for near-duplicates."""
    kept: list[tuple[int, list[dict]]] = []
    dropped: dict[int, int] = {}
    for cid, segs in items:
        dup = next((kid for kid, ksegs in kept if overlap_ratio(segs, ksegs) > threshold), None)
        if dup is not None:
            dropped[cid] = dup
        else:
            kept.append((cid, segs))
    return dropped


def cuts_on_boundaries(segments: list[dict], show: dict[int, EpisodeData]) -> bool:
    """Hard-rule check used by eval: no segment starts or ends inside a dialogue line."""
    for s in segments:
        dialogues = show[s["episode"]].dialogues
        if _inside_dialogue(s["start_s"], dialogues) or _inside_dialogue(s["end_s"], dialogues):
            return False
    return True
