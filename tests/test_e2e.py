"""End-to-end tests against a RUNNING Routelligence proxy (and optionally VeraCache in front of it).

Skipped when nothing listens (e.g. in CI).  ROUTELLIGENCE_URL defaults to http://127.0.0.1:8100,
VERACACHE_CHAIN_URL (a VeraCache whose UPSTREAM_BASE_URL points at Routelligence) is optional.
"""

import os
import uuid

import httpx
import pytest

URL = os.getenv("ROUTELLIGENCE_URL", "http://127.0.0.1:8100")
CHAIN = os.getenv("VERACACHE_CHAIN_URL", "")


def up(u):
    try:
        return bool(u) and httpx.get(f"{u}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


Q = (
    "Question: Which of these is a mammal?\nA) shark\nB) whale\nC) trout\nD) eel\n"
    "Answer with the letter of the correct option only."
)


@pytest.mark.skipif(not up(URL), reason=f"no Routelligence proxy at {URL}")
def test_e2e_route_and_force():
    r = httpx.post(
        f"{URL}/v1/chat/completions",
        timeout=300,
        json={"model": "auto", "messages": [{"role": "user", "content": Q}], "max_tokens": 4, "temperature": 0},
    )
    r.raise_for_status()
    info = r.json()["routelligence"]
    assert info["route"] in ("cheap", "escalated") and 0 <= info["confidence"] <= 1
    assert r.json()["choices"][0]["message"]["content"].strip()
    r = httpx.post(
        f"{URL}/v1/chat/completions",
        timeout=300,
        headers={"X-Routelligence-Threshold": "1.0"},  # valid range is 0..1
        json={"model": "auto", "messages": [{"role": "user", "content": Q}], "max_tokens": 4},
    )
    assert r.status_code == 200 and r.headers["x-routelligence-route"] == "escalated"
    assert httpx.get(f"{URL}/metrics").json()["requests"] >= 2


@pytest.mark.skipif(not up(CHAIN), reason="no VeraCache chain configured (VERACACHE_CHAIN_URL)")
def test_e2e_veracache_in_front():
    sp = f"chain-test {uuid.uuid4()}"
    body = {
        "model": "auto",
        "max_tokens": 4,
        "temperature": 0,
        "messages": [{"role": "system", "content": sp}, {"role": "user", "content": Q}],
    }
    r1 = httpx.post(f"{CHAIN}/v1/chat/completions", json=body, timeout=300)
    assert r1.headers["x-veracache"] == "MISS" and "routelligence" in r1.json()
    r2 = httpx.post(f"{CHAIN}/v1/chat/completions", json=body, timeout=300)
    assert r2.headers["x-veracache"] == "HIT_EXACT"
