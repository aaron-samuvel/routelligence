"""YAML routing policy: first matching rule decides how a request is routed.

Example (see examples/policy.yaml)::

    version: 1
    default: {action: cascade}
    rules:
      - name: code-goes-strong
        match: {any_keywords: [python, sql, stack trace], min_chars: 0}
        action: strong
      - name: short-chit-chat
        match: {max_chars: 40}
        action: cheap
      - name: billing-strict
        match: {headers: {x-team: billing}}
        action: cascade
        error_budget: 0.01

Match fields (all optional, all must hold): ``any_keywords`` (case-insensitive substrings),
``regex`` (Python regex on the last user message), ``min_chars`` / ``max_chars`` (last user
message length), ``tenants`` (list), ``headers`` (exact, case-insensitive names), ``models``
(request model names). Actions: ``cascade`` (calibrated cheap->strong), ``cheap``, ``strong``.
Per-rule overrides: ``error_budget``, ``threshold``, ``cheap_model``, ``strong_model``, ``scorer``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ACTIONS = ("cascade", "cheap", "strong")
MATCH_KEYS = {"any_keywords", "regex", "min_chars", "max_chars", "tenants", "headers", "models"}
RULE_KEYS = {"name", "match", "action", "error_budget", "threshold", "cheap_model", "strong_model", "scorer"}


class PolicyError(ValueError):
    pass


@dataclass
class Rule:
    name: str
    action: str = "cascade"
    any_keywords: list[str] = field(default_factory=list)
    regex: re.Pattern | None = None
    min_chars: int | None = None
    max_chars: int | None = None
    tenants: list[str] = field(default_factory=list)
    headers: dict[str, str] = field(default_factory=dict)
    models: list[str] = field(default_factory=list)
    error_budget: float | None = None
    threshold: float | None = None
    cheap_model: str | None = None
    strong_model: str | None = None
    scorer: str | None = None

    def matches(self, text: str, tenant: str, headers: dict[str, str], model: str) -> bool:
        low = text.lower()
        if self.any_keywords and not any(k in low for k in self.any_keywords):
            return False
        if self.regex is not None and not self.regex.search(text):
            return False
        if self.min_chars is not None and len(text) < self.min_chars:
            return False
        if self.max_chars is not None and len(text) > self.max_chars:
            return False
        if self.tenants and tenant not in self.tenants:
            return False
        if self.models and model not in self.models:
            return False
        return all(headers.get(k, "").lower() == v for k, v in self.headers.items())

    def overrides(self) -> dict:
        keys = ("error_budget", "threshold", "cheap_model", "strong_model", "scorer")
        return {k: getattr(self, k) for k in keys if getattr(self, k) is not None}


@dataclass
class Policy:
    rules: list[Rule]
    default: Rule
    source: str = ""

    def decide(
        self, text: str, tenant: str = "default", headers: dict[str, str] | None = None, model: str = "auto"
    ) -> Rule:
        h = {k.lower(): v for k, v in (headers or {}).items()}
        for r in self.rules:
            if r.matches(text, tenant, h, model):
                return r
        return self.default

    def describe(self) -> dict:
        def d(r: Rule):
            out = {"name": r.name, "action": r.action, **r.overrides()}
            m = {
                k: getattr(r, k)
                for k in ("any_keywords", "min_chars", "max_chars", "tenants", "headers", "models")
                if getattr(r, k) not in (None, [], {})
            }
            if r.regex is not None:
                m["regex"] = r.regex.pattern
            if m:
                out["match"] = m
            return out

        return {"source": self.source, "default": d(self.default), "rules": [d(r) for r in self.rules]}


def _rule(raw: dict, idx: int, scorers: tuple[str, ...]) -> Rule:
    if not isinstance(raw, dict):
        raise PolicyError(f"rule #{idx} must be a mapping")
    unknown = set(raw) - RULE_KEYS
    if unknown:
        raise PolicyError(f"rule #{idx}: unknown keys {sorted(unknown)}")
    name = str(raw.get("name") or f"rule-{idx}")
    action = raw.get("action", "cascade")
    if action not in ACTIONS:
        raise PolicyError(f"rule {name!r}: action must be one of {ACTIONS}")
    m = raw.get("match") or {}
    if not isinstance(m, dict) or set(m) - MATCH_KEYS:
        raise PolicyError(f"rule {name!r}: match keys must be among {sorted(MATCH_KEYS)}")
    r = Rule(name=name, action=action)
    r.any_keywords = [str(k).lower() for k in m.get("any_keywords") or []]
    if m.get("regex"):
        try:
            r.regex = re.compile(m["regex"], re.IGNORECASE)
        except re.error as ex:
            raise PolicyError(f"rule {name!r}: bad regex: {ex}") from ex
    for k in ("min_chars", "max_chars"):
        if m.get(k) is not None:
            if not isinstance(m[k], int) or m[k] < 0:
                raise PolicyError(f"rule {name!r}: {k} must be a non-negative integer")
            setattr(r, k, m[k])
    r.tenants = [str(t) for t in m.get("tenants") or []]
    r.models = [str(t) for t in m.get("models") or []]
    r.headers = {str(k).lower(): str(v).lower() for k, v in (m.get("headers") or {}).items()}
    if raw.get("error_budget") is not None:
        b = float(raw["error_budget"])
        if not 0 < b < 1:
            raise PolicyError(f"rule {name!r}: error_budget must be in (0, 1)")
        r.error_budget = b
    if raw.get("threshold") is not None:
        t = float(raw["threshold"])
        if not 0 <= t <= 1:
            raise PolicyError(f"rule {name!r}: threshold must be in [0, 1]")
        r.threshold = t
    for k in ("cheap_model", "strong_model"):
        if raw.get(k):
            setattr(r, k, str(raw[k]))
    if raw.get("scorer"):
        if raw["scorer"] not in scorers:
            raise PolicyError(f"rule {name!r}: scorer must be one of {scorers}")
        r.scorer = raw["scorer"]
    return r


def parse_policy(text: str, source: str = "<string>", scorers=("logprob", "verifier", "consistency")) -> Policy:
    try:
        doc = yaml.safe_load(text) or {}
    except yaml.YAMLError as ex:
        raise PolicyError(f"{source}: invalid YAML: {ex}") from ex
    if not isinstance(doc, dict):
        raise PolicyError(f"{source}: top level must be a mapping")
    if doc.get("version", 1) != 1:
        raise PolicyError(f"{source}: unsupported policy version {doc.get('version')!r}")
    if set(doc) - {"version", "default", "rules"}:
        raise PolicyError(f"{source}: unknown top-level keys {sorted(set(doc) - {'version', 'default', 'rules'})}")
    default = _rule({"name": "default", **(doc.get("default") or {})}, 0, tuple(scorers))
    if (doc.get("default") or {}).get("match"):
        raise PolicyError(f"{source}: the default rule cannot have match conditions")
    rules = doc.get("rules") or []
    if not isinstance(rules, list):
        raise PolicyError(f"{source}: rules must be a list")
    parsed = [_rule(r, i, tuple(scorers)) for i, r in enumerate(rules, 1)]
    names = [r.name for r in parsed]
    if len(set(names)) != len(names):
        raise PolicyError(f"{source}: rule names must be unique")
    return Policy(parsed, default, source)


def load_policy(path: str | Path, scorers=("logprob", "verifier", "consistency")) -> Policy:
    p = Path(path)
    if not p.exists():
        raise PolicyError(f"POLICY_FILE {p} does not exist")
    return parse_policy(p.read_text(encoding="utf-8"), str(p), scorers)


DEFAULT_POLICY = Policy([], Rule(name="default", action="cascade"), "built-in")
