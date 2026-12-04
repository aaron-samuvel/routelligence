"""Routelligence proxy: OpenAI-compatible /v1/chat/completions with calibrated cascade routing."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import ValidationError

from . import __version__
from .breaker import Breaker
from .calibration import CalibrationTable
from .config import Settings, get_settings
from .llm import AsyncLLMClient
from .metrics import Metrics
from .policy import DEFAULT_POLICY, Policy, PolicyError, load_policy
from .ratelimit import RateLimiter
from .router import Router

log = logging.getLogger("routelligence")
OVERRIDES: dict = {}  # tests inject {"settings", "transport", "veracache_transport"}
PASSTHROUGH_KEYS = ("top_p", "stop", "seed", "presence_penalty", "frequency_penalty", "response_format")
TENANT_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
LOCAL = {"127.0.0.1", "::1", "localhost", "testclient"}
STATIC = Path(__file__).parent / "static"


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {
            "ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S%z"),
            "level": r.levelname,
            "logger": r.name,
            "msg": r.getMessage(),
        }
        d.update(getattr(r, "fields", {}) or {})
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d, default=str)


def setup_logging(fmt: str = "json", level: str = "INFO") -> None:
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter() if fmt == "json" else logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers[:] = []
        logging.getLogger(name).propagate = True


class State:
    settings: Settings
    client: AsyncLLMClient
    veracache: AsyncLLMClient | None = None
    calib: CalibrationTable | None = None
    metrics: Metrics
    router: Router
    policy: Policy = DEFAULT_POLICY
    limiter: RateLimiter
    keys: dict[str, str] = {}
    ready: bool = False


S = State()


def load_calibration(
    s: Settings, cheap: str | None = None, strong: str | None = None, scorer: str | None = None
) -> CalibrationTable | None:
    p = Path(s.calibration_file)
    if not p.exists():
        return None
    t = CalibrationTable.load(p)
    want = (cheap or s.cheap_model, strong or s.strong_model, scorer or s.scorer)
    if (t.cheap_model, t.strong_model, t.scorer) != want:
        log.warning(
            "calibration file does not match the configured cascade - using DEFAULT_THRESHOLD",
            extra={
                "fields": {"file": f"{t.cheap_model}->{t.strong_model}/{t.scorer}", "config": "{}->{}/{}".format(*want)}
            },
        )
        return None
    return t


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = S.settings = OVERRIDES.get("settings") or get_settings()
    S.keys = s.tenant_keys()
    S.policy = load_policy(s.policy_file, ("logprob", "verifier", "consistency")) if s.policy_file else DEFAULT_POLICY
    S.client = AsyncLLMClient(s.upstream_base_url, s.upstream_api_key, s.upstream_timeout_s, OVERRIDES.get("transport"))
    S.veracache = None
    if s.veracache_url:
        S.veracache = AsyncLLMClient(
            s.veracache_url,
            s.veracache_api_key or "unused",
            s.upstream_timeout_s,
            OVERRIDES.get("veracache_transport"),
            headers={"X-VeraCache-Tenant": s.veracache_tenant},
        )
    S.calib = load_calibration(s)
    S.metrics = Metrics()
    S.limiter = RateLimiter(s.rate_limit_rpm, s.rate_limit_burst)
    S.router = Router(
        S.client,
        strong_client=S.veracache,
        breaker=Breaker(s.breaker_failures, s.breaker_cooldown_s),
        fallback=s.fallback,
        price_cheap=s.price_cheap_per_mtok,
        price_strong=s.price_strong_per_mtok,
        samples=s.consistency_samples,
    )
    S.ready = True
    log.info(
        "Routelligence ready",
        extra={
            "fields": {
                "version": __version__,
                "cheap": s.cheap_model,
                "strong": s.strong_model,
                "scorer": s.scorer,
                "calibrated": S.calib is not None,
                "policy": S.policy.source,
                "policy_rules": len(S.policy.rules),
                "veracache": bool(S.veracache),
                "auth": "api_keys" if S.keys else "none",
                "rate_limit_rpm": s.rate_limit_rpm,
            }
        },
    )
    yield
    S.ready = False  # readiness fails first; uvicorn drains in-flight requests (timeout_graceful_shutdown)
    await S.client.aclose()
    if S.veracache:
        await S.veracache.aclose()
    log.info("Routelligence stopped")


app = FastAPI(title="Routelligence", version=__version__, lifespan=lifespan)


def _err(status: int, msg: str, headers: dict | None = None, typ: str = "routelligence_error") -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": typ}}, status_code=status, headers=headers)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error", extra={"fields": {"path": request.url.path}})
    return _err(500, "internal error in Routelligence (see server logs)")


def client_tenant(request: Request) -> tuple[str | None, JSONResponse | None]:
    """With API_KEYS set, the key decides the tenant. Without it, X-Routelligence-Tenant (or 'default')."""
    h = request.headers
    if S.keys:
        auth = h.get("authorization", "")
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else h.get("x-api-key", "")
        tenant = S.keys.get(key)
        if tenant is None:
            S.metrics.inc("auth_failures")
            return None, _err(401, "missing or invalid API key", {"WWW-Authenticate": "Bearer"}, "auth_error")
        return tenant, None
    tenant = h.get("x-routelligence-tenant", "default")
    if not TENANT_RE.match(tenant):
        return None, _err(400, "invalid X-Routelligence-Tenant (letters, digits, _ . - ; max 64)")
    return tenant, None


def admin_error(request: Request) -> JSONResponse | None:
    tok = S.settings.admin_token
    if tok:
        return None if request.headers.get("x-admin-token") == tok else _err(403, "invalid admin token")
    if request.client and request.client.host not in LOCAL:
        return _err(403, "admin endpoints are only allowed from localhost (or set ADMIN_TOKEN)")
    return None


def choose_threshold(budget: float, calib: CalibrationTable | None) -> tuple[float, str]:
    if calib:
        t = calib.threshold(budget)
        if t is not None:
            return t, f"calibrated(budget={budget})"
    return S.settings.default_threshold, "default"


def _float_header(h, name: str, lo: float, hi: float) -> float | None:
    v = h.get(name)
    if v is None or v == "":
        return None
    x = float(v)  # ValueError -> 400 by caller
    if not lo <= x <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return x


def _last_user(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            return m["content"]
    return ""


def _sse(resp: dict, info: dict):
    """Replay a finished completion as OpenAI-style SSE chunks (the routing decision needs the full cheap answer)."""
    base = {
        "id": resp["id"],
        "object": "chat.completion.chunk",
        "created": resp.get("created") or int(time.time()),
        "model": resp.get("model"),
    }
    msg = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    fin = (resp.get("choices") or [{}])[0].get("finish_reason") or "stop"

    async def gen():
        yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]})}\n\n"
        for i in range(0, len(msg), 24):
            d = {**base, "choices": [{"index": 0, "delta": {"content": msg[i : i + 24]}, "finish_reason": None}]}
            yield f"data: {json.dumps(d)}\n\n"
        last = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": fin}], "routelligence": info}
        if resp.get("usage"):
            last["usage"] = resp["usage"]
        yield f"data: {json.dumps(last)}\n\n"
        yield "data: [DONE]\n\n"

    return gen()


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    t0 = time.perf_counter()
    s = S.settings
    if int(request.headers.get("content-length") or 0) > s.max_body_bytes:
        return _err(413, f"request body larger than {s.max_body_bytes} bytes")
    tenant, e = client_tenant(request)
    if e:
        return e
    if S.limiter.enabled:
        ok, retry = S.limiter.allow(tenant)
        if not ok:
            S.metrics.inc("rate_limited")
            return _err(429, "rate limit exceeded", {"Retry-After": str(max(1, int(retry + 0.999)))}, "rate_limited")
    try:
        body = await request.json()
    except Exception:
        return _err(400, "invalid JSON body")
    if not isinstance(body, dict):
        return _err(400, "body must be a JSON object")
    messages = body.get("messages")
    if not messages or not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return _err(400, "'messages' must be a non-empty list of message objects")
    stream = bool(body.get("stream"))
    model = body.get("model") or "auto"
    params = {
        "max_tokens": body.get("max_tokens"),
        "temperature": body.get("temperature"),
        "extra": {k: body[k] for k in PASSTHROUGH_KEYS if k in body},
    }
    h = request.headers
    rule_name = None
    try:
        budget_hdr = _float_header(h, "x-routelligence-error-budget", 1e-6, 0.999)
        thr_hdr = _float_header(h, "x-routelligence-threshold", 0.0, 1.0)
        cost_budget = _float_header(h, "x-routelligence-max-cost-usd", 0.0, 1e6)
        lat_budget = _float_header(h, "x-routelligence-max-latency-ms", 0.0, 1e9)
    except ValueError as ex:
        return _err(400, f"invalid header: {ex}")
    force = (h.get("x-routelligence-force") or "").lower() or None
    if force not in (None, "cheap", "strong"):
        return _err(400, "X-Routelligence-Force must be 'cheap' or 'strong'")
    try:
        if model not in s.routed_names:  # explicit model -> plain pass-through
            c = await S.client.chat(model, messages, logprobs=bool(body.get("logprobs")), **params)
            resp, info = c.raw, {"route": "direct", "models": [model], "answered_by": model}
            route_name, tokens = "direct", {model: c.prompt_tokens + c.completion_tokens}
        else:
            rule = S.policy.decide(_last_user(messages), tenant, dict(h), model)
            rule_name = rule.name if S.policy.source != "built-in" else None
            ov = rule.overrides()
            cheap, strong = ov.get("cheap_model", s.cheap_model), ov.get("strong_model", s.strong_model)
            scorer = ov.get("scorer", s.scorer)
            budget = budget_hdr if budget_hdr is not None else ov.get("error_budget", s.error_budget)
            calib = S.calib if (cheap, strong, scorer) == (s.cheap_model, s.strong_model, s.scorer) else None
            if thr_hdr is not None:
                thr, src = thr_hdr, "header"
            elif "threshold" in ov:
                thr, src = ov["threshold"], "policy"
            else:
                thr, src = choose_threshold(budget, calib)
            action = None if rule.action == "cascade" else rule.action
            r = await S.router.route(
                messages, cheap, strong, thr, scorer, params, force, cost_budget, lat_budget, action
            )
            resp = r.final.raw
            route_name, tokens = r.route, r.tokens_by_model()
            info = {
                "route": r.route,
                "confidence": None if r.confidence is None else round(r.confidence, 4),
                "threshold": thr if thr < 1e8 else None,
                "threshold_source": src,
                "error_budget": budget,
                "scorer": r.scorer,
                "policy_rule": rule_name,
                "answered_by": r.final.model,
                "models": [c.model for c in r.calls],
                "tokens_by_model": tokens,
                "upstream_ms": round(r.total_latency_ms, 1),
            }
            if r.notes:
                info["notes"] = r.notes
            if r.strong_cache:
                info["veracache"] = r.strong_cache
                if r.strong_cache.startswith("HIT"):
                    S.metrics.inc("veracache_hits")
            if r.route.startswith("fallback"):
                S.metrics.inc("fallbacks")
    except httpx.HTTPStatusError as ex:
        S.metrics.inc("upstream_errors")
        return _err(
            ex.response.status_code if ex.response.status_code < 500 else 502,
            f"upstream error: {ex.response.text[:300]}",
            typ="upstream_error",
        )
    except httpx.HTTPError as ex:
        S.metrics.inc("upstream_errors")
        return _err(502, f"upstream LLM unreachable: {type(ex).__name__}", typ="upstream_error")
    if not body.get("logprobs"):
        for ch in resp.get("choices", []):
            ch.pop("logprobs", None)
    resp["id"] = resp.get("id") or f"chatcmpl-rl-{uuid.uuid4().hex[:16]}"
    ms = round((time.perf_counter() - t0) * 1000, 2)
    info["latency_ms"] = ms
    info["tenant"] = tenant
    resp["routelligence"] = info
    S.metrics.record(
        route_name,
        ms,
        tokens,
        tenant=tenant,
        rule=rule_name,
        info={
            k: info.get(k)
            for k in ("route", "confidence", "threshold", "answered_by", "policy_rule", "latency_ms", "veracache")
        }
        | {"prompt": _last_user(messages)[:120]},
    )
    log.info(
        "chat_completion",
        extra={
            "fields": {
                k: info.get(k)
                for k in (
                    "route",
                    "confidence",
                    "threshold",
                    "answered_by",
                    "policy_rule",
                    "latency_ms",
                    "tenant",
                    "veracache",
                )
            }
        },
    )
    headers = {
        "X-Routelligence-Route": info["route"],
        "X-Routelligence-Latency-Ms": str(ms),
        "X-Routelligence-Model": resp.get("model", "") or info.get("answered_by", ""),
        "X-Routelligence-Tenant": tenant,
    }
    for k, hk in (
        ("confidence", "Confidence"),
        ("threshold", "Threshold"),
        ("policy_rule", "Policy-Rule"),
        ("veracache", "VeraCache"),
    ):
        if info.get(k) is not None:
            headers[f"X-Routelligence-{hk}"] = str(info[k])
    if stream:
        S.metrics.inc("streamed")
        return StreamingResponse(_sse(resp, info), media_type="text/event-stream", headers=headers)
    return JSONResponse(resp, headers=headers)


@app.get("/live")
async def live():
    return {"status": "alive", "version": __version__}


@app.get("/ready")
async def ready():
    if not S.ready:
        return JSONResponse({"status": "starting_or_stopping"}, status_code=503)
    return {"status": "ready"}


@app.get("/health")
async def health():
    s = S.settings
    out = {
        "status": "ok",
        "version": __version__,
        "cheap_model": s.cheap_model,
        "strong_model": s.strong_model,
        "scorer": s.scorer,
        "calibrated": S.calib is not None,
        "policy": S.policy.source,
        "policy_rules": len(S.policy.rules),
        "fallback": s.fallback,
        "auth": "api_keys" if S.keys else "none",
        "rate_limit_rpm": s.rate_limit_rpm,
        "circuits": S.router.breaker.status(),
    }
    try:
        r = await S.client.models()
        ids = {m.get("id") for m in r.json().get("data", [])}
        out["upstream"] = "ok" if r.status_code == 200 else f"http {r.status_code}"
        missing = [m for m in (s.cheap_model, s.strong_model) if ids and m not in ids]
        if missing:
            out.update(status="degraded", missing_models=missing)
    except (httpx.HTTPError, ValueError) as ex:
        out.update(status="degraded", upstream=f"unreachable: {type(ex).__name__}")
    if S.veracache:
        try:
            vr = await S.veracache.c.get(S.veracache.base_url.removesuffix("/v1") + "/ready", timeout=5)
            out["veracache"] = "ok" if vr.status_code == 200 else f"http {vr.status_code}"
        except httpx.HTTPError as ex:
            out["veracache"] = f"unreachable: {type(ex).__name__} (strong calls go direct)"
    else:
        out["veracache"] = "off"
    return JSONResponse(out, status_code=200 if out["status"] == "ok" else 503)


def _snapshot() -> dict:
    s = S.settings
    S.metrics.c["veracache_errors"] = S.router.veracache_errors
    snap = S.metrics.snapshot(s.cheap_model, s.strong_model, s.price_cheap_per_mtok, s.price_strong_per_mtok)
    if S.calib:
        snap["calibration"] = {b: v["threshold"] for b, v in S.calib.budgets.items()}
    snap["circuits"] = S.router.breaker.status()
    return snap


@app.get("/metrics")
async def metrics():
    return _snapshot()


@app.get("/metrics/prometheus")
async def metrics_prometheus():
    s = S.settings
    S.metrics.c["veracache_errors"] = S.router.veracache_errors
    txt = S.metrics.prometheus(
        s.cheap_model, s.strong_model, s.price_cheap_per_mtok, s.price_strong_per_mtok, S.router.breaker.status()
    )
    return PlainTextResponse(txt, media_type="text/plain; version=0.0.4")


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    return HTMLResponse((STATIC / "dashboard.html").read_text(encoding="utf-8"))


@app.get("/admin/recent")
async def admin_recent(request: Request, limit: int = 50):
    if e := admin_error(request):
        return e
    return {"recent": S.metrics.recent_requests(max(1, min(limit, 200)))}


@app.get("/admin/policy")
async def admin_policy(request: Request):
    if e := admin_error(request):
        return e
    return S.policy.describe()


@app.post("/admin/policy/reload")
async def admin_policy_reload(request: Request):
    """Re-read POLICY_FILE without a restart. An invalid file is rejected and the old policy stays active."""
    if e := admin_error(request):
        return e
    if not S.settings.policy_file:
        return _err(400, "POLICY_FILE is not set")
    try:
        S.policy = await asyncio.to_thread(load_policy, S.settings.policy_file)
    except PolicyError as ex:
        return _err(400, f"policy not reloaded: {ex}", typ="policy_error")
    log.info("policy reloaded", extra={"fields": {"rules": len(S.policy.rules)}})
    return {"reloaded": True, "rules": len(S.policy.rules)}


@app.post("/admin/policy/test")
async def admin_policy_test(request: Request):
    """Dry-run: which rule would handle this prompt? Body: {"prompt": str, "tenant"?, "headers"?, "model"?}"""
    if e := admin_error(request):
        return e
    try:
        b = await request.json()
        rule = S.policy.decide(
            str(b["prompt"]), b.get("tenant", "default"), b.get("headers") or {}, b.get("model", "auto")
        )
    except (ValueError, KeyError, TypeError):
        return _err(400, 'body must be {"prompt": str, ...}')
    return {"rule": rule.name, "action": rule.action, **rule.overrides()}


@app.get("/v1/models")
async def models():
    try:
        r = await S.client.models()
        data = r.json()
    except (httpx.HTTPError, ValueError) as ex:
        return _err(502, f"upstream LLM unreachable: {type(ex).__name__}", typ="upstream_error")
    data.setdefault("data", []).insert(0, {"id": "auto", "object": "model", "owned_by": "routelligence"})
    return JSONResponse(data, status_code=r.status_code)


def main():  # `python -m routelligence.app`
    import uvicorn

    try:
        s = get_settings()
        if s.policy_file:
            load_policy(s.policy_file)  # fail fast on an invalid policy
    except (ValidationError, PolicyError) as ex:
        print(f"Routelligence configuration error:\n{ex}", file=sys.stderr)
        raise SystemExit(2) from None
    setup_logging(s.log_format, s.log_level)
    uvicorn.run(
        "routelligence.app:app",
        host=s.host,
        port=s.port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=20,
    )


if __name__ == "__main__":
    main()
