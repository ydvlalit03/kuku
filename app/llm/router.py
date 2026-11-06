"""Routes Gemini calls across several API keys and models.

- Each key has its own token bucket (GEMINI_RPM per key); keys are used round-robin.
- A key that gets 429 cools down for the server's retryDelay (or 60 s; 1 h for a daily quota).
- A key that is rejected as invalid is disabled for the life of the process.
- A model that is overloaded (5xx) cools down and the next model in GEMINI_MODELS is tried.
- A model a key cannot use (404 for that key) is skipped for that key only.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

from app.llm.limiter import RateLimiter

DEFAULT_RATE_COOLDOWN_S = 60.0
DAILY_QUOTA_COOLDOWN_S = 3600.0
MODEL_OVERLOAD_COOLDOWN_S = 30.0


def mask(key: str) -> str:
    return f"{key[:6]}…{key[-4:]}" if len(key) > 12 else "…"


def retry_delay_s(message: str) -> float:
    """Cooldown for a 429: daily quota → 1 h; else the server's retryDelay; else 60 s."""
    if re.search(r"per ?day|PerDay|daily", message, re.I):
        return DAILY_QUOTA_COOLDOWN_S
    m = re.search(r"retry[_ ]?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", message, re.I) or \
        re.search(r"retry in (\d+(?:\.\d+)?)\s*s", message, re.I)
    return float(m.group(1)) + 1.0 if m else DEFAULT_RATE_COOLDOWN_S


@dataclass
class KeySlot:
    index: int  # 1-based, safe to log
    key: str
    limiter: RateLimiter
    cooldown_until: float = 0.0
    disabled: str | None = None
    unsupported_models: set[str] = field(default_factory=set)
    calls: int = 0
    rate_limited: int = 0

    @property
    def label(self) -> str:
        return f"key{self.index}"


class NoKeyAvailable(Exception):
    """Every key is disabled or cannot use the requested model."""


class KeyRouter:
    def __init__(self, keys: list[str], rpm: int, clock=time.monotonic, sleep=time.sleep):
        if not keys:
            raise ValueError("KeyRouter needs at least one key")
        self.clock, self.sleep = clock, sleep
        self.slots = [KeySlot(i, k, RateLimiter(rpm, sleep=sleep, clock=clock)) for i, k in enumerate(keys, 1)]
        self._next = 0
        self._lock = threading.Lock()

    def _eligible(self, model: str) -> list[KeySlot]:
        return [s for s in self.slots if not s.disabled and model not in s.unsupported_models]

    def acquire(self, model: str, max_wait_s: float = 600.0) -> KeySlot:
        """Next key that can call `model` now; waits for a rate token or a cooldown if needed."""
        deadline = self.clock() + max_wait_s
        while True:
            with self._lock:
                eligible = self._eligible(model)
                if not eligible:
                    raise NoKeyAvailable(f"no usable key for {model}")
                now = self.clock()
                n = len(self.slots)
                for step in range(n):
                    s = self.slots[(self._next + step) % n]
                    if s in eligible and s.cooldown_until <= now and s.limiter.try_acquire():
                        self._next = (s.index) % n  # start after this key next time
                        s.calls += 1
                        return s
                wait = min(max(s.cooldown_until - now, s.limiter.wait_time()) for s in eligible)
            if self.clock() + wait > deadline:
                raise NoKeyAvailable(f"all keys busy for {wait:.0f}s more")
            self.sleep(min(max(wait, 0.05), 5.0))

    def rate_limited(self, slot: KeySlot, message: str) -> float:
        cool = retry_delay_s(message)
        slot.cooldown_until = self.clock() + cool
        slot.rate_limited += 1
        return cool

    def disable(self, slot: KeySlot, reason: str) -> None:
        slot.disabled = reason[:200]

    def unsupported(self, slot: KeySlot, model: str) -> None:
        slot.unsupported_models.add(model)

    def status(self) -> list[dict]:
        now = self.clock()
        return [{"key": s.label, "masked": mask(s.key), "calls": s.calls, "rate_limited": s.rate_limited,
                 "cooling_s": round(max(0.0, s.cooldown_until - now)), "disabled": s.disabled,
                 "unsupported_models": sorted(s.unsupported_models)} for s in self.slots]


class ModelPicker:
    """Ordered model fallback; an overloaded model cools down and the next one is used."""

    def __init__(self, models: list[str], clock=time.monotonic):
        if not models:
            raise ValueError("ModelPicker needs at least one model")
        self.models = models
        self.clock = clock
        self.cooldown_until = {m: 0.0 for m in models}
        self.dead: set[str] = set()

    def order(self) -> list[str]:
        """Usable models, ready ones first (in configured order), then cooling ones by soonest ready."""
        now = self.clock()
        alive = [m for m in self.models if m not in self.dead]
        ready = [m for m in alive if self.cooldown_until[m] <= now]
        cooling = sorted((m for m in alive if self.cooldown_until[m] > now), key=lambda m: self.cooldown_until[m])
        return ready + cooling

    def overloaded(self, model: str, seconds: float = MODEL_OVERLOAD_COOLDOWN_S) -> None:
        self.cooldown_until[model] = self.clock() + seconds

    def kill(self, model: str) -> None:
        self.dead.add(model)
