"""In-process metrics: JSON snapshot for /metrics and Prometheus text exposition for /metrics/prometheus."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque

import numpy as np

BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)


def _esc(v) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self, window: int = 5000, recent: int = 200):
        self.c = Counter()
        self.tokens = Counter()
        self.routes = Counter()
        self.rules = Counter()
        self.tenants = Counter()
        self.lat = {"cheap": deque(maxlen=window), "escalated": deque(maxlen=window), "other": deque(maxlen=window)}
        self.hist = [0] * (len(BUCKETS_S) + 1)
        self.hist_sum = 0.0
        self.recent: deque = deque(maxlen=recent)
        self.started = time.time()
        self._lock = threading.Lock()

    def inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.c[key] += n

    def record(
        self,
        route: str,
        latency_ms: float,
        tokens_by_model: dict[str, int],
        *,
        tenant: str = "default",
        rule: str | None = None,
        info: dict | None = None,
    ):
        with self._lock:
            self.c["requests"] += 1
            self.routes[route] += 1
            self.tenants[tenant] += 1
            if rule:
                self.rules[rule] += 1
            self.lat[route if route in self.lat else "other"].append(latency_ms)
            self.tokens.update(tokens_by_model)
            s = latency_ms / 1000
            self.hist_sum += s
            for i, b in enumerate(BUCKETS_S):
                if s <= b:
                    self.hist[i] += 1
                    break
            else:
                self.hist[-1] += 1
            if info is not None:
                self.recent.appendleft({"ts": round(time.time(), 3), "tenant": tenant, **info})

    def recent_requests(self, n: int = 50) -> list[dict]:
        with self._lock:
            return list(self.recent)[:n]

    def snapshot(self, cheap: str, strong: str, p_cheap: float, p_strong: float) -> dict:
        def pct(x, q):
            return round(float(np.percentile(list(x), q)), 2) if x else None

        with self._lock:
            n = self.c["requests"]
            decided = sum(v for k, v in self.routes.items() if k in ("cheap", "escalated", "budget_capped"))
            cost = self.tokens[cheap] / 1e6 * p_cheap + self.tokens[strong] / 1e6 * p_strong
            return {
                "requests": n,
                "routes": dict(self.routes),
                "escalation_rate": round(self.routes["escalated"] / decided, 4) if decided else 0.0,
                "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95), "n": len(v)} for k, v in self.lat.items()},
                "tokens_by_model": dict(self.tokens),
                "est_cost_usd": round(cost, 6),
                "price_assumption_usd_per_mtok": {cheap: p_cheap, strong: p_strong},
                "policy_rules": dict(self.rules),
                "requests_by_tenant": dict(self.tenants),
                "fallbacks": self.c["fallbacks"],
                "budget_capped": self.routes["budget_capped"],
                "rate_limited": self.c["rate_limited"],
                "auth_failures": self.c["auth_failures"],
                "upstream_errors": self.c["upstream_errors"],
                "veracache_hits": self.c["veracache_hits"],
                "veracache_errors": self.c["veracache_errors"],
                "streamed": self.c["streamed"],
                "uptime_s": round(time.time() - self.started, 1),
            }

    def prometheus(self, cheap: str, strong: str, p_cheap: float, p_strong: float, breaker: dict | None = None) -> str:
        L: list[str] = []

        def metric(name, typ, help_, samples):
            L.append(f"# HELP {name} {help_}")
            L.append(f"# TYPE {name} {typ}")
            for labels, v in samples:
                lab = ",".join(f'{k}="{_esc(x)}"' for k, x in labels.items())
                L.append(f"{name}{{{lab}}} {v}" if lab else f"{name} {v}")

        with self._lock:
            metric(
                "routelligence_requests_total",
                "counter",
                "Chat completion requests by route.",
                [({"route": r}, v) for r, v in sorted(self.routes.items())],
            )
            metric(
                "routelligence_requests_by_tenant_total",
                "counter",
                "Requests by tenant.",
                [({"tenant": t}, v) for t, v in sorted(self.tenants.items())],
            )
            metric(
                "routelligence_policy_rule_matches_total",
                "counter",
                "Requests decided by each policy rule.",
                [({"rule": r}, v) for r, v in sorted(self.rules.items())],
            )
            metric(
                "routelligence_tokens_total",
                "counter",
                "LLM tokens spent per model (cache hits excluded).",
                [({"model": m}, v) for m, v in sorted(self.tokens.items())],
            )
            cost = self.tokens[cheap] / 1e6 * p_cheap + self.tokens[strong] / 1e6 * p_strong
            metric(
                "routelligence_estimated_cost_usd_total",
                "counter",
                "Estimated spend at the configured (assumed) token prices.",
                [({}, round(cost, 8))],
            )
            for name, key, help_ in (
                (
                    "routelligence_fallbacks_total",
                    "fallbacks",
                    "Requests answered by the other model because one was down.",
                ),
                ("routelligence_rate_limited_total", "rate_limited", "Requests rejected with HTTP 429."),
                ("routelligence_auth_failures_total", "auth_failures", "Requests rejected with HTTP 401."),
                ("routelligence_upstream_errors_total", "upstream_errors", "Requests that failed upstream (5xx/502)."),
                ("routelligence_veracache_hits_total", "veracache_hits", "Strong-model calls served by VeraCache."),
                (
                    "routelligence_veracache_errors_total",
                    "veracache_errors",
                    "VeraCache calls that failed (went direct).",
                ),
                ("routelligence_stream_requests_total", "streamed", "Requests answered as SSE streams."),
            ):
                metric(name, "counter", help_, [({}, self.c[key])])
            if breaker is not None:
                metric(
                    "routelligence_model_circuit_open",
                    "gauge",
                    "1 when a model's circuit breaker is open.",
                    [({"model": m}, int(v["state"] == "open")) for m, v in breaker.items()],
                )
            L.append("# HELP routelligence_request_duration_seconds End-to-end request latency inside the router.")
            L.append("# TYPE routelligence_request_duration_seconds histogram")
            acc = 0
            for b, cnt in zip(BUCKETS_S, self.hist):
                acc += cnt
                L.append(f'routelligence_request_duration_seconds_bucket{{le="{b}"}} {acc}')
            acc += self.hist[-1]
            L.append(f'routelligence_request_duration_seconds_bucket{{le="+Inf"}} {acc}')
            L.append(f"routelligence_request_duration_seconds_sum {round(self.hist_sum, 6)}")
            L.append(f"routelligence_request_duration_seconds_count {acc}")
            L.append("# HELP routelligence_uptime_seconds Seconds since the process started.")
            L.append("# TYPE routelligence_uptime_seconds gauge")
            L.append(f"routelligence_uptime_seconds {round(time.time() - self.started, 1)}")
        return "\n".join(L) + "\n"
