"""Per-model circuit breaker + latency tracker used for model-down fallback and latency budgets."""

from __future__ import annotations

import threading
import time

import httpx


def is_model_down(ex: BaseException) -> bool:
    """Transport errors, timeouts, 5xx and 404 (model not pulled) count as 'model down'; other 4xx do not."""
    if isinstance(ex, httpx.HTTPStatusError):
        return ex.response.status_code >= 500 or ex.response.status_code in (404, 408, 429)
    return isinstance(ex, httpx.HTTPError)


class Breaker:
    def __init__(self, failures: int = 3, cooldown_s: float = 30.0, clock=time.monotonic):
        self.failures, self.cooldown, self.clock = failures, cooldown_s, clock
        self._fail: dict[str, int] = {}
        self._open_until: dict[str, float] = {}
        self._ewma_ms: dict[str, float] = {}
        self._lock = threading.Lock()

    def available(self, model: str) -> bool:
        with self._lock:
            return self.clock() >= self._open_until.get(model, 0.0)

    def success(self, model: str, latency_ms: float | None = None) -> None:
        with self._lock:
            self._fail[model] = 0
            self._open_until.pop(model, None)
            if latency_ms is not None:
                old = self._ewma_ms.get(model)
                self._ewma_ms[model] = latency_ms if old is None else 0.8 * old + 0.2 * latency_ms

    def failure(self, model: str) -> bool:
        """Record a failure; returns True when the breaker (re)opens."""
        with self._lock:
            n = self._fail.get(model, 0) + 1
            self._fail[model] = n
            if n >= self.failures:
                self._open_until[model] = self.clock() + self.cooldown
                return True
            return False

    def latency_estimate(self, model: str) -> float | None:
        with self._lock:
            return self._ewma_ms.get(model)

    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            models = set(self._fail) | set(self._open_until) | set(self._ewma_ms)
            return {
                m: {
                    "state": "open" if now < self._open_until.get(m, 0.0) else "closed",
                    "consecutive_failures": self._fail.get(m, 0),
                    "retry_in_s": round(max(0.0, self._open_until.get(m, 0.0) - now), 1),
                    "latency_ewma_ms": None if m not in self._ewma_ms else round(self._ewma_ms[m], 1),
                }
                for m in sorted(models)
            }
