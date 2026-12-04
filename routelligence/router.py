"""Cascade routing: cheap model first, escalate to the strong model when confidence < threshold.

Also implements model-down fallback (via a circuit breaker), per-request cost / latency budgets and
optional strong-model calls through VeraCache.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field

import httpx

from . import scorers
from .breaker import Breaker, is_model_down
from .llm import Completion
from .prompts import VERIFIER_TEMPLATE

log = logging.getLogger("routelligence.router")

# route values: cheap | escalated | forced_cheap | forced_strong | policy_cheap | policy_strong |
#               fallback_strong (cheap model down) | fallback_cheap (strong model down) | budget_capped


@dataclass
class RouteResult:
    route: str
    final: Completion
    confidence: float | None
    threshold: float | None
    scorer: str
    calls: list[Completion] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def total_latency_ms(self) -> float:
        return sum(c.latency_ms for c in self.calls)

    def tokens_by_model(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.calls:
            if c.cache and c.cache.startswith("HIT"):
                continue  # served from VeraCache: no LLM tokens spent
            out[c.model] = out.get(c.model, 0) + c.prompt_tokens + c.completion_tokens
        return out

    @property
    def strong_cache(self) -> str | None:
        return next((c.cache for c in self.calls if c.cache), None)


def confidence_from_logprobs(c: Completion) -> float:
    """Option-letter probability for multiple-choice style answers, else geometric-mean token prob."""
    letter, p = scorers.option_prob(c.tokens)
    if letter is not None:
        return p
    return scorers.mean_token_prob(c.tokens)


def _last_user(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            return m["content"]
    return ""


async def score(
    client, scorer: str, cheap_model: str, messages: list[dict], first: Completion, params: dict, samples: int = 3
) -> tuple[float, list[Completion]]:
    if scorer == "logprob":
        return confidence_from_logprobs(first), []
    if scorer == "verifier":
        v = VERIFIER_TEMPLATE.format(prompt=_last_user(messages), answer=first.text.strip())
        c = await client.chat(cheap_model, [{"role": "user", "content": v}], max_tokens=2, temperature=0)
        return scorers.yes_prob(c.tokens), [c]
    if scorer == "consistency":
        mt, ex = params.get("max_tokens"), dict(params.get("extra") or {})
        cs = await asyncio.gather(
            *[
                client.chat(cheap_model, messages, max_tokens=mt, temperature=0.8, extra={**ex, "seed": 100 + i})
                for i in range(samples)
            ]
        )
        norm = scorers.parse_letter if scorers.parse_letter(first.text) else (lambda t: t.strip().lower())
        return scorers.agreement([norm(c.text) for c in cs], norm(first.text)), list(cs)
    raise ValueError(f"unknown scorer {scorer!r}")


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, price_per_mtok: float) -> float:
    return (prompt_tokens + completion_tokens) * price_per_mtok / 1e6


class Router:
    """Holds the clients, breaker and prices; ``route()`` makes one routing decision."""

    def __init__(
        self,
        client,
        *,
        strong_client=None,
        breaker: Breaker | None = None,
        fallback: bool = True,
        price_cheap: float = 0.0,
        price_strong: float = 0.0,
        samples: int = 3,
    ):
        self.client = client  # direct upstream (cheap + strong)
        self.strong_client = strong_client  # optional VeraCache in front of the strong model
        self.breaker = breaker or Breaker()
        self.fallback = fallback
        self.price_cheap, self.price_strong, self.samples = price_cheap, price_strong, samples
        self.veracache_errors = 0

    async def _call(self, model: str, messages, params, via_cache: bool = False) -> Completion:
        if via_cache and self.strong_client is not None:
            try:
                c = await self.strong_client.chat(model, messages, **params)
                self.breaker.success(model, None if (c.cache or "").startswith("HIT") else c.latency_ms)
                return c
            except Exception as ex:  # VeraCache down or failing -> go direct, never fail the request for it
                self.veracache_errors += 1
                log.warning(
                    "VeraCache call failed, calling upstream directly", extra={"fields": {"error": str(ex)[:200]}}
                )
        try:
            c = await self.client.chat(model, messages, **params)
        except Exception as ex:
            if is_model_down(ex) and self.breaker.failure(model):
                log.warning("circuit opened", extra={"fields": {"model": model}})
            raise
        self.breaker.success(model, c.latency_ms)
        return c

    def _can_fallback(self, ex: BaseException) -> bool:
        return self.fallback and is_model_down(ex)

    def _spent_usd(self, calls: list[Completion], cheap: str) -> float:
        return sum(
            estimate_cost_usd(
                c.prompt_tokens, c.completion_tokens, self.price_cheap if c.model == cheap else self.price_strong
            )
            for c in calls
        )

    async def route(
        self,
        messages: list[dict],
        cheap_model: str,
        strong_model: str,
        threshold: float,
        scorer: str = "logprob",
        params: dict | None = None,
        force: str | None = None,
        cost_budget_usd: float | None = None,
        latency_budget_ms: float | None = None,
        policy_action: str | None = None,
    ) -> RouteResult:
        params = dict(params or {})
        if force in ("cheap", "strong"):
            policy_action = None  # an explicit header beats the policy
        want_strong = force == "strong" or policy_action == "strong"
        want_cheap = force == "cheap" or policy_action == "cheap"
        label = "forced" if force in ("strong", "cheap") else "policy"

        if want_strong:
            try:
                s = await self._call(strong_model, messages, params, via_cache=True)
                return RouteResult(f"{label}_strong", s, None, threshold, scorer, [s])
            except Exception as ex:
                if not self._can_fallback(ex):
                    raise
                c = await self._call(cheap_model, messages, params)
                return RouteResult(
                    "fallback_cheap",
                    c,
                    None,
                    threshold,
                    scorer,
                    [c],
                    [f"{strong_model} unavailable: {type(ex).__name__}"],
                )

        # cheap first (skip it while its breaker is open)
        first: Completion | None = None
        down_note = None
        if self.breaker.available(cheap_model) or not self.fallback:
            try:
                first = await self._call(cheap_model, messages, params)
            except Exception as ex:
                if not self._can_fallback(ex):
                    raise
                down_note = f"{cheap_model} unavailable: {type(ex).__name__}"
        else:
            down_note = f"{cheap_model} circuit open"
        if first is None:
            s = await self._call(strong_model, messages, params, via_cache=True)
            return RouteResult("fallback_strong", s, None, threshold, scorer, [s], [down_note])

        if want_cheap:
            return RouteResult(f"{label}_cheap", first, None, threshold, scorer, [first])

        try:
            conf, extra = await score(self.client, scorer, cheap_model, messages, first, params, self.samples)
        except httpx.HTTPError as ex:  # a failing scorer call must not fail the request: escalate instead
            conf, extra = 0.0, []
            log.warning("scorer failed; escalating", extra={"fields": {"error": str(ex)[:200]}})
        calls = [first, *extra]
        if conf >= threshold:
            return RouteResult("cheap", first, conf, threshold, scorer, calls)

        # per-request budgets: keep the cheap answer when escalating would exceed them
        notes = []
        if cost_budget_usd is not None:
            est = self._spent_usd(calls, cheap_model) + estimate_cost_usd(
                first.prompt_tokens, params.get("max_tokens") or max(first.completion_tokens, 64), self.price_strong
            )
            if est > cost_budget_usd:
                notes.append(f"escalation would cost ~${est:.6f} > budget ${cost_budget_usd:.6f}")
        if latency_budget_ms is not None:
            spent = sum(c.latency_ms for c in calls)
            est_ms = self.breaker.latency_estimate(strong_model) or 0.0
            if spent + est_ms > latency_budget_ms:
                notes.append(f"escalation would take ~{spent + est_ms:.0f} ms > budget {latency_budget_ms:.0f} ms")
        if notes:
            return RouteResult("budget_capped", first, conf, threshold, scorer, calls, notes)

        if not self.breaker.available(strong_model) and self.fallback:
            return RouteResult(
                "fallback_cheap", first, conf, threshold, scorer, calls, [f"{strong_model} circuit open"]
            )
        try:
            strong = await self._call(strong_model, messages, params, via_cache=True)
        except Exception as ex:
            if not self._can_fallback(ex):
                raise
            return RouteResult(
                "fallback_cheap",
                first,
                conf,
                threshold,
                scorer,
                calls,
                [f"{strong_model} unavailable: {type(ex).__name__}"],
            )
        return RouteResult("escalated", strong, conf, threshold, scorer, [*calls, strong])


async def route(
    client, messages, cheap_model, strong_model, threshold, scorer="logprob", params=None, force=None, samples=3
) -> RouteResult:
    """Backward-compatible functional API (no fallback, no budgets)."""
    r = Router(client, fallback=False, samples=samples)
    return await r.route(messages, cheap_model, strong_model, threshold, scorer, params, force)
