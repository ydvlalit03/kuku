"""Stage 1: parse screenplay text files into timed events with stable IDs.

File shape (one event = head line, timing line, one or more text lines, blank line):

    EPISODE NUMBER: Episode 1
    EPISODE LOGLINE: ...
    CONTINUITY NOTES: ...
    --- SCRIPT START ---
    SCENE 01
    Scene heading: INT. CATHEDRAL – DAY
    Scene start: 00:00.00
    Scene end: 02:18.00
    Actions and dialogue:

    **MATRIARCH (Cold, Commanding):**
    Start: (00:11.30) | End: (00:13.10)
    "You should turn around, Juliana."
    --- SCRIPT END ---

The single-line form (head, timing and text on one line) is accepted too.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_TS = r"\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?"
HEAD_RE = re.compile(r"^\*\*(?P<head>.+?):\*\*\s*(?P<rest>.*)$")
TIMING_RE = re.compile(
    rf"^Start:\s*\((?P<start>{_TS})\)\s*\|\s*End:\s*\((?P<end>{_TS})\)\s*(?P<text>.*)$", re.I
)
HEADER_RE = re.compile(r"^(?P<key>EPISODE NUMBER|EPISODE LOGLINE|CONTINUITY NOTES)\s*:\s*(?P<val>.*)$", re.I)
SCENE_RE = re.compile(r"^SCENE\s+(?P<num>\d+)\s*$", re.I)
SCENE_FIELD_RE = re.compile(r"^Scene (?P<key>heading|start|end)\s*:\s*(?P<val>.*)$", re.I)
SKIP_RE = re.compile(r"^(Actions and dialogue:|--- SCRIPT START ---)\s*$", re.I)
END_RE = re.compile(r"^--- SCRIPT END ---", re.I)

KIND_BY_HEAD = {"CAMERA": "camera", "ACTION": "action", "SOUND FX": "sfx", "SFX": "sfx", "SOUND": "sfx"}
# Paren groups on a speaker head that are delivery tags, not emotion.
SPEAKER_TAGS = {"O.S.", "OS", "V.O.", "VO", "O.C.", "OC", "OFF-SCREEN", "OFF SCREEN", "CONT'D", "CONT’D", "CONTD"}


def parse_ts(value: str) -> float:
    parts = value.split(":")
    secs = float(parts[-1])
    mins = int(parts[-2])
    hours = int(parts[-3]) if len(parts) == 3 else 0
    return round(hours * 3600 + mins * 60 + secs, 3)


def fmt_ts(seconds: float) -> str:
    m, s = divmod(max(seconds, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


@dataclass
class ParsedEvent:
    event_id: str
    seq: int
    kind: str
    speaker: str | None
    emotion: str | None
    start_s: float
    end_s: float
    text: str
    scene: str | None


@dataclass
class ParsedEpisode:
    number: int
    logline: str = ""
    continuity: str = ""
    duration_s: float = 0.0
    events: list[ParsedEvent] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    source_name: str = ""


def parse_head(head: str) -> tuple[str, str | None, str | None]:
    """Return (kind, speaker, emotion) for a '**HEAD:**' block."""
    upper = head.strip().upper()
    if upper in KIND_BY_HEAD:
        return KIND_BY_HEAD[upper], None, None
    groups = re.findall(r"\(([^)]*)\)", head)
    speaker = re.sub(r"\([^)]*\)", "", head).strip().upper()
    speaker = re.sub(r"\s+", " ", speaker)
    emotions = [g.strip() for g in groups if g.strip().upper() not in SPEAKER_TAGS and g.strip()]
    return "dialogue", speaker or None, ", ".join(emotions) or None


def _clean_text(kind: str, text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if kind == "dialogue" and len(text) >= 2 and text[0] in "\"“" and text[-1] in "\"”":
        text = text[1:-1].strip()
    return text


def parse_episode(text: str, source_name: str = "") -> ParsedEpisode:
    ep = ParsedEpisode(number=0, source_name=source_name)
    raw: list[dict] = []  # events before ID assignment
    cur: dict | None = None  # event being read
    pending_head: tuple[str, str | None, str | None] | None = None
    scene_num: str | None = None
    scene_heading: str | None = None
    scene_ends: list[float] = []

    def close_event() -> None:
        nonlocal cur
        if cur is not None:
            raw.append(cur)
            cur = None

    for lineno, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            close_event()
            continue
        if END_RE.match(s):
            close_event()
            break
        if m := HEADER_RE.match(s):
            key, val = m["key"].upper(), m["val"].strip()
            if key == "EPISODE NUMBER":
                n = re.search(r"\d+", val)
                if n:
                    ep.number = int(n.group())
            elif key == "EPISODE LOGLINE":
                ep.logline = val
            else:
                ep.continuity = val
            continue
        if SKIP_RE.match(s):
            continue
        if m := SCENE_RE.match(s):
            close_event()
            scene_num, scene_heading = m["num"], None
            continue
        if m := SCENE_FIELD_RE.match(s):
            key, val = m["key"].lower(), m["val"].strip()
            if key == "heading":
                scene_heading = val
            elif key == "end":
                try:
                    scene_ends.append(parse_ts(val))
                except (ValueError, IndexError):
                    ep.warnings.append(f"line {lineno}: bad scene end '{val}'")
            continue
        if m := HEAD_RE.match(s):
            close_event()
            pending_head = parse_head(m["head"])
            rest = m["rest"].strip()
            if not rest:
                continue
            s = rest  # single-line form: timing follows the head
        if m := TIMING_RE.match(s):
            close_event()
            if pending_head is None:
                ep.warnings.append(f"line {lineno}: timing line with no head")
                continue
            kind, speaker, emotion = pending_head
            pending_head = None
            scene = f"SCENE {scene_num}" + (f": {scene_heading}" if scene_heading else "") if scene_num else None
            cur = {
                "kind": kind, "speaker": speaker, "emotion": emotion,
                "start_s": parse_ts(m["start"]), "end_s": parse_ts(m["end"]),
                "text": m["text"], "scene": scene, "line": lineno,
            }
            continue
        if cur is not None:
            cur["text"] = f"{cur['text']} {s}".strip()  # text body / wrapped continuation
        elif pending_head is None:
            ep.warnings.append(f"line {lineno}: unrecognised line '{s[:60]}'")
    close_event()

    if ep.number == 0:
        ep.warnings.append("missing EPISODE NUMBER")
    seq = 0
    for r in raw:
        if r["end_s"] < r["start_s"]:
            ep.warnings.append(f"line {r['line']}: end before start, event dropped")
            continue
        seq += 1
        ep.events.append(ParsedEvent(
            event_id=f"E{ep.number:02d}-{seq:03d}", seq=seq, kind=r["kind"], speaker=r["speaker"],
            emotion=r["emotion"], start_s=r["start_s"], end_s=r["end_s"],
            text=_clean_text(r["kind"], r["text"]), scene=r["scene"],
        ))
    ends = scene_ends + [e.end_s for e in ep.events]
    ep.duration_s = max(ends) if ends else 0.0
    if not ep.events:
        ep.warnings.append("no events parsed")
    return ep


def parse_show(files: dict[str, str]) -> tuple[list[ParsedEpisode], list[str]]:
    """Parse many episode files. Returns episodes sorted by number and show-level warnings."""
    episodes: list[ParsedEpisode] = []
    warnings: list[str] = []
    seen: dict[int, str] = {}
    for name, text in sorted(files.items()):
        ep = parse_episode(text, source_name=name)
        warnings.extend(f"{name}: {w}" for w in ep.warnings)
        if ep.number in seen:
            warnings.append(f"{name}: duplicate episode {ep.number} (also in {seen[ep.number]}), skipped")
            continue
        seen[ep.number] = name
        episodes.append(ep)
    episodes.sort(key=lambda e: e.number)
    return episodes, warnings
