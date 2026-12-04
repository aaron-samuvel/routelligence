"""Minimal client for any OpenAI-compatible chat endpoint (Ollama /v1, LiteLLM, vLLM, VeraCache)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx


@dataclass
class Token:
    token: str
    logprob: float
    top: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class Completion:
    model: str
    text: str
    tokens: list[Token]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    raw: dict
    cache: str | None = None  # X-VeraCache status when the call went through VeraCache

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "text": self.text,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
            "tokens": [[t.token, t.logprob, t.top] for t in self.tokens],
        }


def _parse(model: str, j: dict, ms: float) -> Completion:
    ch = j["choices"][0]
    toks = []
    for t in ((ch.get("logprobs") or {}).get("content")) or []:
        toks.append(
            Token(
                t["token"],
                float(t["logprob"]),
                [(x["token"], float(x["logprob"])) for x in t.get("top_logprobs") or []],
            )
        )
    u = j.get("usage") or {}
    return Completion(
        model,
        ch["message"].get("content") or "",
        toks,
        int(u.get("prompt_tokens") or 0),
        int(u.get("completion_tokens") or 0),
        ms,
        j,
    )


def build_body(model, messages, max_tokens=None, temperature=None, logprobs=True, top_logprobs=5, extra=None) -> dict:
    body = dict(extra or {})
    body.update(model=model, messages=messages, stream=False)
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    return body


class LLMClient:
    """Synchronous client (scripts)."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434/v1", api_key: str = "ollama", timeout: float = 600):
        self.c = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    def chat(self, model, messages, **kw) -> Completion:
        t = time.perf_counter()
        r = self.c.post("/chat/completions", json=build_body(model, messages, **kw))
        r.raise_for_status()
        return _parse(model, r.json(), (time.perf_counter() - t) * 1000)


class AsyncLLMClient:
    """Async client (proxy)."""

    def __init__(
        self, base_url: str, api_key: str = "ollama", timeout: float = 600, transport=None, headers: dict | None = None
    ):
        self.base_url = base_url.rstrip("/")
        self.c = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}", **(headers or {})},
        )

    async def chat(self, model, messages, **kw) -> Completion:
        t = time.perf_counter()
        r = await self.c.post("/chat/completions", json=build_body(model, messages, **kw))
        r.raise_for_status()
        c = _parse(model, r.json(), (time.perf_counter() - t) * 1000)
        c.cache = r.headers.get("x-veracache")
        return c

    async def models(self) -> httpx.Response:
        return await self.c.get("/models", timeout=5)

    async def aclose(self):
        await self.c.aclose()
