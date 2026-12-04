import pytest
from fastapi.testclient import TestClient

from routelligence import app as appmod
from routelligence.config import Settings
from tests import fakes


@pytest.fixture()
def client(tmp_path, request):
    fakes.calls.clear()
    fakes.down.clear()
    extra = dict(getattr(request, "param", {}) or {})
    appmod.OVERRIDES.update(
        settings=Settings(
            _env_file=None,
            cheap_model="cheap",
            strong_model="strong",
            calibration_file=str(tmp_path / "none.json"),
            default_threshold=0.8,
            **extra,
        ),
        transport=fakes.transport,
        veracache_transport=fakes.veracache_transport,
    )
    with TestClient(appmod.app) as c:
        yield c
    appmod.OVERRIDES.clear()


def ask(c, q, model="auto", headers=None, **kw):
    return c.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": q}], **kw},
        headers=headers or {},
    )


def test_health_and_models(client):
    assert client.get("/health").json()["status"] == "ok"
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids[0] == "auto" and "cheap" in ids


def test_routes_and_headers(client):
    r = ask(client, "easy one")
    assert r.status_code == 200 and r.headers["X-Routelligence-Route"] == "cheap"
    assert r.headers["X-Routelligence-Model"] == "cheap"
    assert "logprobs" not in r.json()["choices"][0]  # stripped unless the client asked for them
    r = ask(client, "hard one")
    assert r.headers["X-Routelligence-Route"] == "escalated"
    info = r.json()["routelligence"]
    assert info["answered_by"] == "strong" and info["models"] == ["cheap", "strong"]
    assert float(r.headers["X-Routelligence-Confidence"]) < 0.8


def test_header_overrides(client):
    assert ask(client, "hard", headers={"X-Routelligence-Threshold": "0.1"}).headers["X-Routelligence-Route"] == "cheap"
    assert (
        ask(client, "easy", headers={"X-Routelligence-Force": "strong"}).headers["X-Routelligence-Route"]
        == "forced_strong"
    )


def test_passthrough_and_params(client):
    r = ask(client, "anything", model="strong", max_tokens=7, temperature=0.1, top_p=0.5)
    assert r.headers["X-Routelligence-Route"] == "direct"
    sent = fakes.calls[-1]
    assert sent["model"] == "strong" and sent["max_tokens"] == 7 and sent["top_p"] == 0.5


def test_metrics(client):
    ask(client, "easy")
    ask(client, "hard")
    m = client.get("/metrics").json()
    assert m["requests"] == 2 and m["escalation_rate"] == 0.5
    assert m["tokens_by_model"] == {"cheap": 22, "strong": 11}


def test_errors(client):
    assert client.post("/v1/chat/completions", json={}).status_code == 400
    assert client.post("/v1/chat/completions", json={"messages": "nope"}).status_code == 400
    assert ask(client, "x", headers={"X-Routelligence-Error-Budget": "abc"}).status_code == 400
    assert ask(client, "x", headers={"X-Routelligence-Force": "medium"}).status_code == 400
    assert client.post("/v1/chat/completions", content=b"nope").status_code == 400


# ---------------------------------------------------------------- v0.1 production features
import json  # noqa: E402

import httpx  # noqa: E402

from routelligence.breaker import Breaker  # noqa: E402
from routelligence.ratelimit import RateLimiter  # noqa: E402


def sse_events(r):
    return [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: ") and x != "data: [DONE]"]


def test_streaming_replays_routed_answer(client):
    r = ask(client, "hard one", stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["X-Routelligence-Route"] == "escalated"
    ev = sse_events(r)
    text = "".join((c.get("delta") or {}).get("content") or "" for e in ev for c in e["choices"])
    assert text == "B" and ev[-1]["routelligence"]["answered_by"] == "strong" and r.text.strip().endswith("[DONE]")
    assert client.get("/metrics").json()["streamed"] == 1


def test_cheap_model_down_falls_back_to_strong(client):
    fakes.down.add("cheap")
    r = ask(client, "easy one")
    assert r.status_code == 200 and r.headers["X-Routelligence-Route"] == "fallback_strong"
    assert r.json()["routelligence"]["answered_by"] == "strong" and "notes" in r.json()["routelligence"]
    m = client.get("/metrics").json()
    assert m["fallbacks"] == 1 and m["circuits"]["cheap"]["consecutive_failures"] == 1


def test_strong_model_down_keeps_cheap_answer(client):
    fakes.down.add("strong")
    r = ask(client, "hard one")
    assert r.status_code == 200 and r.headers["X-Routelligence-Route"] == "fallback_cheap"
    assert r.json()["routelligence"]["answered_by"] == "cheap"
    r = ask(client, "easy", headers={"X-Routelligence-Force": "strong"})
    assert r.headers["X-Routelligence-Route"] == "fallback_cheap"


def test_both_models_down_is_502(client):
    fakes.down.update({"cheap", "strong"})
    r = ask(client, "hard one")
    assert r.status_code == 502 and r.json()["error"]["type"] == "upstream_error"
    assert client.get("/metrics").json()["upstream_errors"] == 1


@pytest.mark.parametrize("client", [{"breaker_failures": 2, "breaker_cooldown_s": 60}], indirect=True)
def test_circuit_breaker_skips_down_model(client):
    fakes.down.add("cheap")
    ask(client, "easy 1")
    ask(client, "easy 2")  # second failure opens the circuit
    n = len(fakes.calls)
    r = ask(client, "easy 3")
    assert r.headers["X-Routelligence-Route"] == "fallback_strong"
    assert [c["model"] for c in fakes.calls[n:]] == ["strong"]  # cheap was not even tried
    assert client.get("/metrics").json()["circuits"]["cheap"]["state"] == "open"
    assert 'routelligence_model_circuit_open{model="cheap"} 1' in client.get("/metrics/prometheus").text


@pytest.mark.parametrize("client", [{"fallback": False}], indirect=True)
def test_fallback_can_be_disabled(client):
    fakes.down.add("strong")
    assert ask(client, "hard one").status_code == 502


def test_breaker_unit():
    t = [0.0]
    b = Breaker(failures=2, cooldown_s=10, clock=lambda: t[0])
    assert b.available("m") and not b.failure("m") and b.failure("m") and not b.available("m")
    t[0] = 11
    assert b.available("m")
    b.success("m", 100)
    b.success("m", 200)
    assert b.latency_estimate("m") == pytest.approx(120)


def test_cost_budget_header_caps_escalation(client):
    # escalation estimate: (10 prompt + 64 completion) tokens x $0.30/M = $0.0000222 (+ cheap call spend)
    r = ask(client, "hard one", headers={"X-Routelligence-Max-Cost-Usd": "0.00001"})
    assert r.headers["X-Routelligence-Route"] == "budget_capped"
    assert r.json()["routelligence"]["answered_by"] == "cheap" and "budget" in r.json()["routelligence"]["notes"][0]
    r = ask(client, "hard one", headers={"X-Routelligence-Max-Cost-Usd": "0.01"})
    assert r.headers["X-Routelligence-Route"] == "escalated"


def test_latency_budget_header_caps_escalation(client):
    ask(client, "hard warmup")  # teaches the breaker the strong model's latency
    r = ask(client, "hard one", headers={"X-Routelligence-Max-Latency-Ms": "0"})
    assert r.headers["X-Routelligence-Route"] == "budget_capped"


def test_error_budget_header_uses_calibration(client, tmp_path):
    from routelligence.calibration import CalibrationTable

    t = CalibrationTable("cheap", "strong", "logprob", budgets={"0.01": {"threshold": 0.99}, "0.1": {"threshold": 0.2}})
    appmod.S.calib = t
    r = ask(client, "hard one", headers={"X-Routelligence-Error-Budget": "0.1"})
    assert r.headers["X-Routelligence-Route"] == "cheap" and r.json()["routelligence"]["threshold"] == 0.2
    r = ask(client, "easy one", headers={"X-Routelligence-Error-Budget": "0.01"})
    assert r.headers["X-Routelligence-Route"] == "escalated"


POLICY = """
version: 1
default: {action: cascade}
rules:
  - name: code-strong
    match: {any_keywords: [python, sql]}
    action: strong
  - name: greet-cheap
    match: {regex: "^(hi|hello)\\\\b", max_chars: 30}
    action: cheap
  - name: premium
    match: {headers: {x-tier: premium}}
    threshold: 0.99
"""


@pytest.fixture()
def policy_client(tmp_path):
    p = tmp_path / "policy.yaml"
    p.write_text(POLICY)
    fakes.calls.clear()
    fakes.down.clear()
    appmod.OVERRIDES.update(
        settings=Settings(
            _env_file=None,
            cheap_model="cheap",
            strong_model="strong",
            policy_file=str(p),
            calibration_file=str(tmp_path / "none.json"),
            default_threshold=0.8,
        ),
        transport=fakes.transport,
    )
    with TestClient(appmod.app) as c:
        yield c, p
    appmod.OVERRIDES.clear()


def test_yaml_policy_routes(policy_client):
    c, p = policy_client
    r = ask(c, "easy: write python to sort a list")
    assert (
        r.headers["X-Routelligence-Route"] == "policy_strong"
        and r.headers["X-Routelligence-Policy-Rule"] == "code-strong"
    )
    r = ask(c, "hello there")
    assert r.headers["X-Routelligence-Route"] == "policy_cheap"
    r = ask(c, "easy question", headers={"X-Tier": "premium"})  # 0.95 < policy threshold 0.99
    assert (
        r.headers["X-Routelligence-Route"] == "escalated" and r.json()["routelligence"]["threshold_source"] == "policy"
    )
    r = ask(c, "easy question")
    assert r.headers["X-Routelligence-Route"] == "cheap" and r.json()["routelligence"]["policy_rule"] == "default"
    assert (
        ask(c, "python", headers={"X-Routelligence-Force": "cheap"}).headers["X-Routelligence-Route"] == "forced_cheap"
    )
    assert c.get("/metrics").json()["policy_rules"]["code-strong"] == 2
    assert c.post("/admin/policy/test", json={"prompt": "hi"}).json()["rule"] == "greet-cheap"
    assert [x["name"] for x in c.get("/admin/policy").json()["rules"]] == ["code-strong", "greet-cheap", "premium"]


def test_policy_reload_and_bad_file_kept_out(policy_client):
    c, p = policy_client
    p.write_text("version: 1\nrules:\n  - name: all-strong\n    action: strong\n")
    assert c.post("/admin/policy/reload").json() == {"reloaded": True, "rules": 1}
    assert ask(c, "easy").headers["X-Routelligence-Route"] == "policy_strong"
    p.write_text("version: 1\nrules:\n  - name: x\n    action: teleport\n")
    r = c.post("/admin/policy/reload")
    assert r.status_code == 400 and "action" in r.json()["error"]["message"]
    assert ask(c, "easy").headers["X-Routelligence-Route"] == "policy_strong"  # old policy still active


@pytest.mark.parametrize("client", [{"veracache_url": "http://veracache.test/v1"}], indirect=True)
def test_veracache_integration_caches_strong_answers(client):
    fakes.vc_cache.clear()
    fakes.vc_calls.clear()
    r1 = ask(client, "hard question")
    assert r1.headers["X-Routelligence-Route"] == "escalated" and r1.headers["X-Routelligence-VeraCache"] == "MISS"
    r2 = ask(client, "hard question")
    assert r2.headers["X-Routelligence-VeraCache"] == "HIT_EXACT"
    assert r2.json()["routelligence"]["tokens_by_model"] == {"cheap": 11}  # strong tokens not spent again
    assert all(c["tenant"] == "routelligence" and c["body"]["model"] == "strong" for c in fakes.vc_calls)
    m = client.get("/metrics").json()
    assert m["veracache_hits"] == 1
    assert client.get("/health").json()["veracache"] == "ok"
    fakes.down.add("vc-down")  # VeraCache failing -> strong called directly, request still succeeds
    r3 = ask(client, "another hard question")
    assert r3.status_code == 200 and r3.json()["routelligence"]["answered_by"] == "strong"
    assert client.get("/metrics").json()["veracache_errors"] == 1


@pytest.mark.parametrize("client", [{"api_keys": "key-alpha-123:alpha,key-beta-4567:beta"}], indirect=True)
def test_api_keys_and_tenants(client):
    assert ask(client, "easy").status_code == 401
    assert ask(client, "easy", headers={"Authorization": "Bearer wrong-key-000"}).status_code == 401
    r = ask(client, "easy", headers={"Authorization": "Bearer key-alpha-123"})
    assert r.status_code == 200 and r.headers["X-Routelligence-Tenant"] == "alpha"
    m = client.get("/metrics").json()
    assert m["auth_failures"] == 2 and m["requests_by_tenant"] == {"alpha": 1}


@pytest.mark.parametrize("client", [{"rate_limit_rpm": 60, "rate_limit_burst": 2}], indirect=True)
def test_rate_limit_per_tenant(client):
    codes = [ask(client, "easy", headers={"X-Routelligence-Tenant": "t1"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = ask(client, "easy", headers={"X-Routelligence-Tenant": "t1"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert ask(client, "easy", headers={"X-Routelligence-Tenant": "t2"}).status_code == 200


def test_ratelimiter_unit():
    t = [0.0]
    rl = RateLimiter(60, 1, clock=lambda: t[0])
    assert rl.allow("a")[0] and not rl.allow("a")[0]
    t[0] = 1.01
    assert rl.allow("a")[0]


@pytest.mark.parametrize("client", [{"max_body_bytes": 200}], indirect=True)
def test_body_limit(client):
    assert ask(client, "x" * 500).status_code == 413


@pytest.mark.parametrize("client", [{"admin_token": "secret-admin"}], indirect=True)
def test_admin_token_and_dashboard(client):
    ask(client, "easy one")
    assert client.get("/admin/recent").status_code == 403
    rec = client.get("/admin/recent", headers={"X-Admin-Token": "secret-admin"}).json()["recent"]
    assert rec[0]["route"] == "cheap" and rec[0]["prompt"] == "easy one"
    d = client.get("/dashboard")
    assert d.status_code == 200 and "Routelligence dashboard" in d.text
    assert "easy one" not in client.get("/metrics").text  # no prompts in public metrics


def test_probes_and_prometheus(client):
    assert client.get("/live").json()["status"] == "alive"
    assert client.get("/ready").json()["status"] == "ready"
    ask(client, "easy one")
    ask(client, "hard one")
    txt = client.get("/metrics/prometheus").text
    assert 'routelligence_requests_total{route="cheap"} 1' in txt
    assert 'routelligence_requests_total{route="escalated"} 1' in txt
    assert 'routelligence_tokens_total{model="strong"} 11' in txt
    assert "routelligence_request_duration_seconds_count 2" in txt


def test_settings_validation(tmp_path):
    from pydantic import ValidationError

    for bad in (
        {"error_budget": 2},
        {"scorer": "magic"},
        {"api_keys": "short:x"},
        {"upstream_base_url": "ftp://x"},
        {"port": 0},
        {"breaker_failures": 0},
        {"log_format": "xml"},
        {"rate_limit_rpm": -1},
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad)


def test_upstream_unreachable_is_502(tmp_path):
    def boom(request):
        raise httpx.ConnectError("refused")

    appmod.OVERRIDES.update(
        settings=Settings(
            _env_file=None,
            cheap_model="cheap",
            strong_model="strong",
            fallback=True,
            calibration_file=str(tmp_path / "none.json"),
        ),
        transport=httpx.MockTransport(boom),
    )
    with TestClient(appmod.app) as c:
        r = ask(c, "hello")
        assert r.status_code == 502 and r.json()["error"]["type"] == "upstream_error"
        assert c.get("/health").status_code == 503
        assert c.get("/v1/models").status_code == 502
    appmod.OVERRIDES.clear()
