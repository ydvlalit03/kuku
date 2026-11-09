"""Stage 6: rank judged clips (code) and write rank reasons for the top few (1 LLM call)."""
from __future__ import annotations

from dataclasses import dataclass

from app.llm.client import LLMClient
from app.llm.schemas import RankReasonOut
from app.pipeline.common import segments_overlap_s


@dataclass
class Scored:
    candidate_id: int
    episode: int
    segments: list[dict]
    duration_s: float
    hook_s: float
    cliff_s: float
    stand_s: float
    hook: str = ""
    cliffhanger: str = ""
    why: str = ""
    bonus: float = 0.0  # deterministic script signals (signals.py), small by design
    final: float = 0.0


def final_score(hook: float, cliff: float, stand: float, weights: dict, bonus: float = 0.0) -> float:
    """Weighted judge scores plus the small signal bonus, clamped to 0–10."""
    raw = weights["hook"] * hook + weights["cliffhanger"] * cliff + weights["standalone"] * stand + bonus
    return round(max(0.0, min(10.0, raw)), 2)


def rank(items: list[Scored], weights: dict, top_n: int, max_per_episode: int) -> list[Scored]:
    for it in items:
        it.final = final_score(it.hook_s, it.cliff_s, it.stand_s, weights, it.bonus)
    ordered = sorted(items, key=lambda x: (-x.final, x.episode, x.segments[0]["start_s"]))
    picked: list[Scored] = []
    per_ep: dict[int, int] = {}
    for it in ordered:
        if per_ep.get(it.episode, 0) >= max_per_episode:
            continue
        if any(segments_overlap_s(it.segments, p.segments) > 0 for p in picked):
            continue
        picked.append(it)
        per_ep[it.episode] = per_ep.get(it.episode, 0) + 1
        if len(picked) >= top_n:
            break
    return picked


def template_reason(rank_no: int, it: Scored) -> str:
    dims = {"hook": it.hook_s, "cliffhanger": it.cliff_s, "standalone": it.stand_s}
    best = max(dims, key=dims.get)
    extra = "; episode 1 sends viewers to the show's start" if it.episode == 1 else ""
    return f"Rank {rank_no}: final score {it.final}, strongest on {best} ({dims[best]:.1f}){extra}."


def rank_reasons(client: LLMClient | None, ranked: list[Scored], top: int, version: str,
                 run_id: int | None = None) -> dict[int, str]:
    """{rank: reason} for every ranked promo; LLM writes the top `top`, template fills the rest."""
    reasons = {i + 1: template_reason(i + 1, it) for i, it in enumerate(ranked)}
    if client is None or not ranked or top <= 0:
        return reasons
    variables = {"promos": [
        {"rank": i + 1, "episode": it.episode, "duration_s": it.duration_s, "final_score": it.final,
         "hook": it.hook, "cliffhanger": it.cliffhanger, "why": it.why}
        for i, it in enumerate(ranked[:top])]}
    out: RankReasonOut = client.generate("rank_reason", version, variables, RankReasonOut, run_id=run_id)
    for r in out.reasons:
        if 1 <= r.rank <= min(top, len(ranked)) and r.reason.strip():
            reasons[r.rank] = r.reason.strip()
    return reasons
