"""Exercise every documented Routelligence feature against REAL running processes (real Ollama
models, a real temporary VeraCache instance). Starts its own instances on spare ports, so it never
touches your main proxy. Writes results/live_feature_check.json.

    python scripts/live_feature_check.py [--upstream http://127.0.0.1:11434/v1] [--veracache-dir ../veracache]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHECKS: list[dict] = []
PROCS: list[subprocess.Popen] = []
QUESTION = (
    "Which gas do green plants take in from the air to make food?\n"
    "A) Oxygen\nB) Carbon dioxide\nC) Nitrogen\nD) Helium\nAnswer with the letter only."
)
HARD = (
    "A student hangs a 2 kg mass from a spring and it stretches 10 cm. What is the spring constant? "
    "A) 0.2 N/m B) 20 N/m C) 196 N/m D) 1960 N/m. Answer with the letter only."
)


def check(name, ok, detail=""):
    CHECKS.append({"feature": name, "ok": bool(ok), "detail": str(detail)[:300]})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def wait_ready(port, p, logf, timeout=240):
    for _ in range(timeout * 2):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=2).status_code == 200:
                return p
        except httpx.HTTPError:
            pass
        if p.poll() is not None:
            raise SystemExit(f"instance on {port} exited; see {logf}")
        time.sleep(0.5)
    raise SystemExit(f"instance on {port} did not become ready; see {logf}")


def start_rl(port, env_extra, tmp, upstream, wait=True):
    env = {
        **os.environ,
        "UPSTREAM_BASE_URL": upstream,
        "PORT": str(port),
        "HOST": "127.0.0.1",
        "LOG_FORMAT": "json",
        "POLICY_FILE": "",
        "VERACACHE_URL": "",
        "API_KEYS": "",
        "ADMIN_TOKEN": "",
        "RATE_LIMIT_RPM": "0",
        **env_extra,
    }
    logf = f"{tmp}/rl_{port}.log"
    log = open(logf, "w")
    p = subprocess.Popen([sys.executable, "-m", "routelligence.app"], cwd=ROOT, env=env, stdout=log, stderr=log)
    PROCS.append(p)
    return (wait_ready(port, p, logf) if wait else p), logf


def stop(p, timeout=30):
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.kill()
    return p.returncode


def chat(base, prompt, headers=None, stream=False, max_tokens=16, model="auto", timeout=300):
    return httpx.post(
        f"{base}/v1/chat/completions",
        headers=headers or {},
        timeout=timeout,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": stream,
        },
    )


def H(r, k):
    return r.headers.get(f"x-routelligence-{k}")


def cli(*args, env=None):
    r = subprocess.run(
        [sys.executable, "-m", "routelligence.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, **(env or {})},
    )
    return r.returncode, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--veracache-dir", default=str(ROOT.parent / "veracache"))
    ap.add_argument("--keep-tmp", action="store_true")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="rl_live_")
    t0 = time.time()
    try:
        run(a, tmp)
    finally:
        for p in PROCS:
            if p.poll() is None:
                stop(p, 10)
        if not a.keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    n_ok = sum(c["ok"] for c in CHECKS)
    out = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "elapsed_s": round(time.time() - t0, 1),
        "passed": n_ok,
        "total": len(CHECKS),
        "checks": CHECKS,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "live_feature_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n{n_ok}/{len(CHECKS)} checks passed -> results/live_feature_check.json")
    sys.exit(0 if n_ok == len(CHECKS) else 1)


def run(a, tmp):
    up = a.upstream
    # ---------- a real, temporary VeraCache for the strong-model calls ----------
    vdir = Path(a.veracache_dir)
    vpy = vdir / ".venv" / "bin" / "python"
    vport = 8115
    venv = {
        **os.environ,
        "DATABASE_URL": f"sqlite:///{tmp}/vc.db",
        "UPSTREAM_BASE_URL": up,
        "LLM_MODEL": "llama3.2:3b",
        "PORT": str(vport),
        "HOST": "127.0.0.1",
        "API_KEYS": "",
        "ADMIN_TOKEN": "",
        "VERIFIER": "",
        "RATE_LIMIT_RPM": "0",
        "LOG_FORMAT": "json",
    }
    vlog = f"{tmp}/vc.log"
    vp = subprocess.Popen(
        [str(vpy), "-m", "veracache.app"], cwd=vdir, env=venv, stdout=open(vlog, "w"), stderr=subprocess.STDOUT
    )
    PROCS.append(vp)
    wait_ready(vport, vp, vlog)

    # ---------- main instance: keys, admin token, policy, VeraCache, body limit ----------
    pol = Path(tmp) / "policy.yaml"
    shutil.copy(ROOT / "examples" / "policy.yaml", pol)
    port = 8111
    base = f"http://127.0.0.1:{port}"
    K = {"Authorization": "Bearer livekey-alpha"}
    ADM = {"X-Admin-Token": "adm-secret-123"}
    p, logf = start_rl(
        port,
        {
            "API_KEYS": "livekey-alpha:alpha,livekey-beta-1:beta",
            "ADMIN_TOKEN": "adm-secret-123",
            "POLICY_FILE": str(pol),
            "VERACACHE_URL": f"http://127.0.0.1:{vport}/v1",
            "MAX_BODY_BYTES": "20000",
        },
        tmp,
        up,
    )
    r = httpx.get(f"{base}/health", timeout=30)
    h = r.json()
    check(
        "/health ok: models present, calibrated, policy loaded, VeraCache reachable",
        r.status_code == 200 and h["calibrated"] and h["policy_rules"] == 3 and h["veracache"] == "ok",
        {k: h.get(k) for k in ("status", "calibrated", "policy_rules", "veracache", "auth", "upstream")},
    )
    check("/live and /ready return 200", all(httpx.get(f"{base}/{x}").status_code == 200 for x in ("live", "ready")))
    r = httpx.get(f"{base}/v1/models", timeout=30)
    ids = [m["id"] for m in r.json().get("data", [])]
    check(
        "/v1/models lists 'auto' plus upstream models",
        r.status_code == 200 and ids[0] == "auto" and len(ids) > 1,
        ids[:4],
    )

    r = chat(base, QUESTION)
    check("API key required (401 without key)", r.status_code == 401, r.status_code)
    r = chat(base, QUESTION, {"Authorization": "Bearer wrong-key-xyz"})
    check("wrong API key -> 401", r.status_code == 401, r.status_code)

    r = chat(base, QUESTION, K)
    b = r.json() if r.status_code == 200 else {}
    info = b.get("routelligence", {})
    check(
        "cascade answers 'auto' with routing headers + body info",
        r.status_code == 200
        and H(r, "route") in ("cheap", "escalated")
        and H(r, "confidence") is not None
        and H(r, "threshold") is not None
        and H(r, "tenant") == "alpha"
        and info.get("route") == H(r, "route"),
        {k: H(r, k) for k in ("route", "model", "confidence", "threshold", "tenant", "policy-rule")},
    )
    check(
        "default ERROR_BUDGET=0.02 uses calibrated threshold 0.96",
        H(r, "threshold") == "0.96" and info.get("error_budget") == 0.02,
        H(r, "threshold"),
    )
    r = chat(base, QUESTION, {**K, "X-Routelligence-Error-Budget": "0.1"})
    check("X-Routelligence-Error-Budget: 0.1 -> threshold 0.64", H(r, "threshold") == "0.64", H(r, "threshold"))
    r = chat(base, QUESTION, {**K, "X-Routelligence-Threshold": "0.0"})
    check("X-Routelligence-Threshold: 0 keeps the cheap answer", H(r, "route") == "cheap", H(r, "route"))
    r = chat(base, QUESTION, {**K, "X-Routelligence-Force": "cheap"})
    check(
        "X-Routelligence-Force: cheap",
        H(r, "route") == "forced_cheap" and H(r, "model") == "qwen2.5:0.5b",
        H(r, "route"),
    )

    # VeraCache: first strong call MISS, identical second call HIT
    r1 = chat(base, HARD, {**K, "X-Routelligence-Force": "strong"})
    r2 = chat(base, HARD, {**K, "X-Routelligence-Force": "strong"})
    check(
        "X-Routelligence-Force: strong answered by llama3.2:3b",
        H(r1, "route") == "forced_strong" and "llama3.2:3b" in (H(r1, "model") or ""),
        (H(r1, "route"), H(r1, "model")),
    )
    check(
        "strong calls go through VeraCache: MISS then HIT",
        (H(r1, "veracache") or "").upper().startswith("MISS") and (H(r2, "veracache") or "").upper().startswith("HIT"),
        (H(r1, "veracache"), H(r2, "veracache"), H(r1, "latency-ms"), H(r2, "latency-ms")),
    )
    check(
        "VeraCache hit is faster than the miss",
        float(H(r2, "latency-ms") or 1e9) < float(H(r1, "latency-ms") or 0),
        (H(r1, "latency-ms"), H(r2, "latency-ms")),
    )

    # policy rules
    r = chat(base, "Write a function that reverses a string in Python.", K, max_tokens=48)
    check(
        "policy rule code-and-math-go-strong -> policy_strong",
        H(r, "route") == "policy_strong" and H(r, "policy-rule") == "code-and-math-go-strong",
        (H(r, "route"), H(r, "policy-rule")),
    )
    r = chat(base, "hello there", K)
    check(
        "policy rule tiny-greetings-stay-cheap -> policy_cheap",
        H(r, "route") == "policy_cheap" and H(r, "model") == "qwen2.5:0.5b",
        (H(r, "route"), H(r, "policy-rule")),
    )
    r = chat(base, QUESTION, {**K, "x-tier": "premium"})
    info = r.json().get("routelligence", {})
    check(
        "header rule premium-tenant-strict-budget applies error_budget 0.01 (threshold 0.99)",
        H(r, "policy-rule") == "premium-tenant-strict-budget"
        and info.get("error_budget") == 0.01
        and H(r, "threshold") == "0.99",
        (H(r, "route"), H(r, "threshold"), info.get("error_budget")),
    )

    # per-request budgets (threshold 1.0 forces the cascade to want escalation)
    r = chat(base, QUESTION, {**K, "X-Routelligence-Threshold": "1.0", "X-Routelligence-Max-Cost-Usd": "0.0000001"})
    check(
        "cost budget caps escalation -> budget_capped",
        H(r, "route") == "budget_capped" and H(r, "model") == "qwen2.5:0.5b",
        (H(r, "route"), r.json().get("routelligence", {}).get("notes")),
    )
    r = chat(base, QUESTION, {**K, "X-Routelligence-Threshold": "1.0", "X-Routelligence-Max-Latency-Ms": "5"})
    check(
        "latency budget caps escalation -> budget_capped",
        H(r, "route") == "budget_capped",
        (H(r, "route"), r.json().get("routelligence", {}).get("notes")),
    )
    r = chat(base, QUESTION, {**K, "X-Routelligence-Threshold": "1.0"})
    check("threshold 1.0 without budgets escalates", H(r, "route") == "escalated", (H(r, "route"), H(r, "model")))

    # pass-through
    r = chat(base, "Say OK.", K, model="qwen2.5:0.5b", max_tokens=4)
    check(
        "non-routed model name is passed through (direct)",
        r.status_code == 200 and H(r, "route") == "direct",
        H(r, "route"),
    )

    # streaming
    with httpx.stream(
        "POST",
        f"{base}/v1/chat/completions",
        headers=K,
        timeout=300,
        json={"model": "auto", "messages": [{"role": "user", "content": QUESTION}], "max_tokens": 16, "stream": True},
    ) as s:
        lines = [ln for ln in s.iter_lines() if ln.startswith("data: ")]
        ctype = s.headers.get("content-type", "")
        route = s.headers.get("x-routelligence-route")
    txt, last = "", {}
    for ln in lines:
        if ln.strip() != "data: [DONE]":
            last = json.loads(ln[6:])
            for c in last.get("choices") or []:
                txt += (c.get("delta") or {}).get("content") or ""
    check(
        "stream=true returns SSE with routing info and [DONE]",
        "text/event-stream" in ctype
        and lines[-1].strip() == "data: [DONE]"
        and txt
        and "routelligence" in last
        and route,
        (route, txt[:30]),
    )

    # validation and limits
    r = chat(base, QUESTION, {**K, "X-Routelligence-Error-Budget": "abc"})
    check("invalid X-Routelligence-Error-Budget -> 400", r.status_code == 400, r.status_code)
    r = chat(base, QUESTION, {**K, "X-Routelligence-Force": "medium"})
    check("invalid X-Routelligence-Force -> 400", r.status_code == 400, r.status_code)
    r = chat(base, "x" * 30000, K)
    check("body over MAX_BODY_BYTES -> 413", r.status_code == 413, r.status_code)
    r = httpx.post(
        f"{base}/v1/chat/completions", headers={**K, "content-type": "application/json"}, content=b"{bad json"
    )
    check("malformed JSON -> 400", r.status_code == 400, r.status_code)

    # admin + metrics
    r = httpx.get(f"{base}/admin/recent", timeout=10)
    check("admin endpoints need X-Admin-Token (403)", r.status_code == 403, r.status_code)
    r = httpx.get(f"{base}/admin/recent", headers=ADM, timeout=10)
    rec = r.json().get("recent", [])
    check("/admin/recent lists routed requests", r.status_code == 200 and len(rec) >= 10, len(rec))
    r = httpx.get(f"{base}/admin/policy", headers=ADM, timeout=10)
    check("/admin/policy describes rules", r.status_code == 200 and "code-and-math-go-strong" in r.text, r.status_code)
    r = httpx.post(
        f"{base}/admin/policy/test", headers=ADM, json={"prompt": "here is a traceback from my app"}, timeout=10
    )
    check("/admin/policy/test dry-run", r.json().get("rule") == "code-and-math-go-strong", r.json())
    pol.write_text(pol.read_text() + "  - name: live-added\n    match: {any_keywords: [zebra]}\n    action: cheap\n")
    r = httpx.post(f"{base}/admin/policy/reload", headers=ADM, timeout=10)
    r2 = chat(base, "Tell me about the zebra.", K)
    check(
        "policy hot reload picks up a new rule",
        r.json().get("rules") == 4 and H(r2, "policy-rule") == "live-added",
        (r.json(), H(r2, "route")),
    )
    pol.write_text("version: 1\nrules:\n  - name: broken\n    action: teleport\n")
    r = httpx.post(f"{base}/admin/policy/reload", headers=ADM, timeout=10)
    r2 = httpx.get(f"{base}/health", timeout=30)
    check(
        "invalid policy reload rejected, old policy kept",
        r.status_code == 400 and r2.json().get("policy_rules") == 4,
        (r.status_code, r.json().get("error", {}).get("message", "")[:80]),
    )
    m = httpx.get(f"{base}/metrics", timeout=10).json()
    check(
        "/metrics JSON: routes, tenants, VeraCache hits, cost estimate",
        m["requests"] >= 15
        and m["veracache_hits"] >= 1
        and "alpha" in m["requests_by_tenant"]
        and m["est_cost_usd"] > 0,
        {k: m.get(k) for k in ("requests", "routes", "veracache_hits", "budget_capped", "streamed", "auth_failures")},
    )
    prom = httpx.get(f"{base}/metrics/prometheus", timeout=10).text
    check(
        "/metrics/prometheus exposes counters and latency histogram",
        all(
            x in prom
            for x in (
                "routelligence_requests_total",
                "routelligence_request_duration_seconds_bucket",
                "routelligence_veracache_hits_total",
                "routelligence_model_circuit_open",
            )
        ),
        len(prom.splitlines()),
    )
    r = httpx.get(f"{base}/dashboard", timeout=10)
    check("/dashboard serves HTML", r.status_code == 200 and "<html" in r.text.lower(), len(r.text))

    # CLI against the live instance
    cenv = {
        "ROUTELLIGENCE_URL": base,
        "ROUTELLIGENCE_API_KEY": "livekey-alpha",
        "ROUTELLIGENCE_ADMIN_TOKEN": "adm-secret-123",
    }
    rc, out = cli("health", env=cenv)
    check("CLI health", rc == 0 and '"calibrated"' in out, out[:80])
    rc, out = cli("stats", env=cenv)
    check("CLI stats", rc == 0 and '"requests"' in out, out[:80])
    rc, out = cli("ask", QUESTION, "--budget", "0.05", env=cenv)
    check("CLI ask --budget", rc == 0 and "route" in out, out[:120].replace("\n", " "))
    rc, out = cli("ask", "hello friend", "--stream", env=cenv)
    check("CLI ask --stream", rc == 0 and len(out.strip()) > 0, out[:120].replace("\n", " "))
    rc, out = cli("policy", env=cenv)
    check("CLI policy (admin)", rc == 0 and "live-added" in out, out[:80])
    shutil.copy(ROOT / "examples" / "policy.yaml", pol)
    rc, out = cli("reload-policy", env=cenv)
    check("CLI reload-policy", rc == 0 and '"rules": 3' in out, out[:80])
    rc, out = cli("policy-check", "examples/policy.yaml", "--prompt", "hello", "--prompt", "prove that 2+2=4")
    check(
        "CLI policy-check shows the matching rule",
        rc == 0 and "tiny-greetings-stay-cheap" in out and "code-and-math-go-strong" in out,
        out[:120].replace("\n", " "),
    )
    rc, out = cli("policy-check", str(pol.with_name("missing.yaml")))
    check("CLI policy-check fails on a missing/invalid file", rc != 0, out[:80])
    # calibrate from a CSV of the real recorded runs -> must reproduce results/calibration.json
    sys.path.insert(0, str(ROOT / "scripts"))
    from common import load_table  # noqa: E402

    df = load_table()
    cpath = Path(tmp) / "labelled.csv"
    with open(cpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["confidence", "cheap_correct", "strong_correct"])
        for _, row in df.iterrows():
            w.writerow([row["qwen2.5:0.5b|logprob"], int(row["qwen2.5:0.5b|correct"]), int(row["llama3.2:3b|correct"])])
    outp = Path(tmp) / "cal.json"
    rc, out = cli("calibrate", str(cpath), "--cheap", "qwen2.5:0.5b", "--strong", "llama3.2:3b", "--out", str(outp))
    ref = json.loads((ROOT / "results" / "calibration.json").read_text())["budgets"]
    got = json.loads(outp.read_text())["budgets"] if outp.exists() else {}
    check(
        "CLI calibrate reproduces results/calibration.json from the labelled CSV",
        rc == 0 and all(abs(got[k]["threshold"] - ref[k]["threshold"]) < 1e-9 for k in ref),
        {k: got.get(k, {}).get("threshold") for k in ref},
    )

    # graceful shutdown + JSON logs
    import threading

    inflight = {}

    def slow():
        inflight["r"] = chat(
            base, "Explain photosynthesis in two sentences.", {**K, "X-Routelligence-Force": "strong"}, max_tokens=60
        )

    th = threading.Thread(target=slow)
    th.start()
    time.sleep(0.4)
    t = time.time()
    rc = stop(p)
    th.join(60)
    logtxt = Path(logf).read_text()
    ri = inflight.get("r")
    check(
        "in-flight request finishes during shutdown (200 after SIGTERM)",
        ri is not None and ri.status_code == 200,
        (
            ri.status_code if ri is not None else None,
            ri.headers.get("x-routelligence-latency-ms") if ri is not None else None,
        ),
    )
    # uvicorn re-raises SIGTERM after a clean shutdown, so the exit status is -15 (or 0); what matters
    # is that the lifespan shutdown ran to completion.
    check(
        "SIGTERM -> graceful shutdown (lifespan completes, 'Routelligence stopped')",
        rc in (0, -signal.SIGTERM) and "Routelligence stopped" in logtxt and "Application shutdown complete" in logtxt,
        (rc, round(time.time() - t, 1)),
    )
    lines = [ln for ln in logtxt.splitlines() if ln.strip()]
    ok_json = sum(1 for ln in lines if ln.startswith("{") and json.loads(ln).get("level"))
    check("logs are JSON lines", lines and ok_json == len(lines), f"{ok_json}/{len(lines)}")

    # ---------- rate limit ----------
    p, _ = start_rl(8112, {"RATE_LIMIT_RPM": "2", "RATE_LIMIT_BURST": "2"}, tmp, up)
    codes = [
        chat("http://127.0.0.1:8112", "hi", {"X-Routelligence-Force": "cheap"}, max_tokens=2).status_code
        for _ in range(3)
    ]
    r = chat("http://127.0.0.1:8112", "hi", {"X-Routelligence-Force": "cheap"}, max_tokens=2)
    check(
        "per-tenant rate limit -> 429 with Retry-After",
        codes[:2] == [200, 200] and codes[2] == 429 and r.headers.get("retry-after"),
        codes,
    )
    r = chat(
        "http://127.0.0.1:8112",
        "hi",
        {"X-Routelligence-Force": "cheap", "X-Routelligence-Tenant": "other"},
        max_tokens=2,
    )
    check("rate limit is per tenant (other tenant still 200)", r.status_code == 200, r.status_code)
    r = chat("http://127.0.0.1:8112", "hi", {"X-Routelligence-Tenant": "bad tenant!"}, max_tokens=2)
    check("invalid X-Routelligence-Tenant -> 400", r.status_code == 400, r.status_code)
    stop(p)

    # ---------- cheap model missing -> fallback_strong + circuit breaker ----------
    p, _ = start_rl(
        8113, {"CHEAP_MODEL": "no-such-model:0.1b", "BREAKER_FAILURES": "2", "BREAKER_COOLDOWN_S": "300"}, tmp, up
    )
    rs = [chat("http://127.0.0.1:8113", QUESTION) for _ in range(3)]
    check(
        "cheap model down -> fallback_strong answers",
        all(r.status_code == 200 and H(r, "route") == "fallback_strong" for r in rs),
        [H(r, "route") for r in rs],
    )
    hh = httpx.get("http://127.0.0.1:8113/health", timeout=30)
    circ = hh.json().get("circuits", {})
    check(
        "circuit opens after BREAKER_FAILURES; /health degraded (503) lists the missing model",
        hh.status_code == 503
        and "no-such-model:0.1b" in hh.json().get("missing_models", [])
        and json.dumps(circ).count("open") >= 1,
        circ,
    )
    notes = rs[-1].json().get("routelligence", {}).get("notes", [])
    check("third request skips the open circuit (no cheap call)", any("circuit open" in n for n in notes), notes)
    stop(p)

    # ---------- strong model missing -> fallback_cheap ----------
    p, _ = start_rl(8114, {"STRONG_MODEL": "no-such-model:9b"}, tmp, up)
    r = chat("http://127.0.0.1:8114", QUESTION, {"X-Routelligence-Threshold": "1.0"})
    check(
        "strong model down during escalation -> fallback_cheap keeps the cheap answer",
        r.status_code == 200 and H(r, "route") == "fallback_cheap" and H(r, "model") == "qwen2.5:0.5b",
        (r.status_code, H(r, "route")),
    )
    stop(p)

    # ---------- VeraCache down -> strong calls go direct ----------
    p, _ = start_rl(8117, {"VERACACHE_URL": "http://127.0.0.1:9/v1"}, tmp, up)
    r = chat("http://127.0.0.1:8117", HARD, {"X-Routelligence-Force": "strong"})
    m = httpx.get("http://127.0.0.1:8117/metrics", timeout=10).json()
    hv = httpx.get("http://127.0.0.1:8117/health", timeout=30).json()
    check(
        "VeraCache down -> strong call still succeeds directly, veracache_errors counted",
        r.status_code == 200 and m["veracache_errors"] >= 1 and hv["veracache"].startswith("unreachable"),
        (r.status_code, m["veracache_errors"], hv["veracache"]),
    )
    stop(p)

    # ---------- upstream dead ----------
    p, _ = start_rl(8116, {}, tmp, "http://127.0.0.1:9/v1")
    r = chat("http://127.0.0.1:8116", QUESTION, timeout=30)
    hh = httpx.get("http://127.0.0.1:8116/health", timeout=30)
    check("upstream unreachable -> 502 OpenAI-style error", r.status_code == 502 and "error" in r.json(), r.status_code)
    check(
        "upstream unreachable -> /health 503, /live still 200",
        hh.status_code == 503 and httpx.get("http://127.0.0.1:8116/live").status_code == 200,
        hh.json().get("upstream"),
    )
    stop(p)

    # ---------- startup validation ----------
    for name, extra in (
        ("ERROR_BUDGET=5", {"ERROR_BUDGET": "5"}),
        ("SCORER=magic", {"SCORER": "magic"}),
        ("invalid POLICY_FILE", {"POLICY_FILE": str(pol.with_name("bad.yaml"))}),
    ):
        if "POLICY" in name:
            pol.with_name("bad.yaml").write_text("version: 1\nrules:\n  - name: x\n    action: teleport\n")
        p, lf = start_rl(8118, extra, tmp, up, wait=False)
        try:
            rc = p.wait(60)
        except subprocess.TimeoutExpired:
            rc = None
            stop(p)
        check(
            f"bad config ({name}) refuses to start (exit 2)",
            rc == 2,
            (rc, Path(lf).read_text().strip().splitlines()[-1][:100] if Path(lf).read_text().strip() else ""),
        )
    stop(vp)


if __name__ == "__main__":
    main()
