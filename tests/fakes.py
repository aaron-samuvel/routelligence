"""A fake OpenAI-compatible upstream: the cheap model is confident only on prompts containing 'easy'."""

import json
import math

import httpx

calls: list[dict] = []
down: set[str] = set()  # models that currently fail with HTTP 500
vc_cache: dict[str, dict] = {}  # fake VeraCache: exact-match cache of strong answers
vc_calls: list[dict] = []


def _lp(tok, p, top):
    return {
        "token": tok,
        "logprob": math.log(p),
        "top_logprobs": [{"token": a, "logprob": math.log(b)} for a, b in top],
    }


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"object": "list", "data": [{"id": "cheap"}, {"id": "strong"}]})
    body = json.loads(request.content)
    calls.append(body)
    m, q = body["model"], body["messages"][-1]["content"]
    if m in down:
        return httpx.Response(500, json={"error": "model crashed"})
    if "Proposed answer" in q:  # verifier
        p = 0.9 if "easy" in q else 0.2
        content, lps = "Yes", [_lp("Yes", p, [("Yes", p), ("No", 1 - p)])]
    elif m == "cheap":
        p = 0.95 if "easy" in q else 0.3
        if body.get("temperature", 0) > 0:  # samples: agree on easy, disagree on hard
            content = "A" if "easy" in q else "ABCD"[body.get("seed", 0) % 4]
        else:
            content = "A"
        lps = [_lp(content, p, [(content, p), ("B", (1 - p) / 2), ("C", (1 - p) / 2)])]
    else:
        content, lps = "B", [_lp("B", 0.99, [("B", 0.99)])]
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": m,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                    "logprobs": {"content": lps},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        },
    )


transport = httpx.MockTransport(handler)


def vc_handler(request: httpx.Request) -> httpx.Response:
    """Fake VeraCache in front of the same upstream: caches by (model, last message)."""
    if request.url.path.endswith("/ready"):
        return httpx.Response(200, json={"status": "ready"})
    body = json.loads(request.content)
    vc_calls.append({"body": body, "tenant": request.headers.get("x-veracache-tenant")})
    if "vc-down" in down:
        return httpx.Response(503, json={"error": "veracache down"})
    key = body["model"] + "|" + body["messages"][-1]["content"]
    if key in vc_cache:
        return httpx.Response(200, json=vc_cache[key], headers={"X-VeraCache": "HIT_EXACT"})
    r = handler(request)
    if r.status_code == 200:
        vc_cache[key] = json.loads(r.content)
    return httpx.Response(r.status_code, content=r.content, headers={"X-VeraCache": "MISS"})


veracache_transport = httpx.MockTransport(vc_handler)
