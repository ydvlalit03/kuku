import threading
import time


class RateLimiter:
    """Token bucket: at most `rpm` acquisitions per minute; rpm <= 0 disables limiting.
    A lock also serialises callers, so only one LLM call runs at a time."""

    def __init__(self, rpm: int, sleep=time.sleep, clock=time.monotonic):
        self.rpm = rpm
        self.capacity = max(1, rpm)
        self.tokens = float(self.capacity)
        self.sleep, self.clock = sleep, clock
        self.updated = clock()
        self.lock = threading.Lock()

    def _refill(self) -> None:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rpm / 60.0)
        self.updated = now

    def try_acquire(self) -> bool:
        """Take a token if one is available, without waiting."""
        if self.rpm <= 0:
            return True
        self._refill()
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False

    def wait_time(self) -> float:
        """Seconds until the next token is available."""
        if self.rpm <= 0:
            return 0.0
        self._refill()
        return 0.0 if self.tokens >= 1 else (1 - self.tokens) * 60.0 / self.rpm

    def acquire(self) -> None:
        if self.rpm <= 0:
            return
        with self.lock:
            while not self.try_acquire():
                self.sleep(self.wait_time())
