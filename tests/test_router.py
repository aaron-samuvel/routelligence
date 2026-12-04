import asyncio

import pytest

from routelligence.llm import AsyncLLMClient
from routelligence.router import route
from tests import fakes


def run(coro):
    return asyncio.run(coro)


def msgs(q):
    return [{"role": "user", "content": q}]


@pytest.fixture()
def client():
    fakes.calls.clear()
    return AsyncLLMClient("http://fake/v1", transport=fakes.transport)


def test_logprob_keep_and_escalate(client):
    r = run(route(client, msgs("easy question"), "cheap", "strong", 0.8))
    assert r.route == "cheap" and r.final.model == "cheap" and r.confidence > 0.9
    r = run(route(client, msgs("hard question"), "cheap", "strong", 0.8))
    assert r.route == "escalated" and r.final.model == "strong" and len(r.calls) == 2
    assert r.tokens_by_model() == {"cheap": 11, "strong": 11}


def test_forced(client):
    assert run(route(client, msgs("hard"), "cheap", "strong", 0.8, force="cheap")).route == "forced_cheap"
    r = run(route(client, msgs("easy"), "cheap", "strong", 0.8, force="strong"))
    assert r.route == "forced_strong" and len(r.calls) == 1


def test_verifier_scorer(client):
    assert run(route(client, msgs("easy"), "cheap", "strong", 0.5, scorer="verifier")).route == "cheap"
    r = run(route(client, msgs("hard"), "cheap", "strong", 0.5, scorer="verifier"))
    assert r.route == "escalated" and len(r.calls) == 3


def test_consistency_scorer(client):
    r = run(route(client, msgs("easy"), "cheap", "strong", 0.99, scorer="consistency", samples=3))
    assert r.route == "cheap" and r.confidence == 1.0 and len(r.calls) == 4
    r = run(route(client, msgs("hard"), "cheap", "strong", 0.99, scorer="consistency", samples=3))
    assert r.route == "escalated"


def test_unknown_scorer(client):
    with pytest.raises(ValueError):
        run(route(client, msgs("easy"), "cheap", "strong", 0.5, scorer="magic"))
