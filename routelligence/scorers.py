"""Confidence scorers for a cheap model's answer. All return a value in [0, 1]."""

from __future__ import annotations

import math
import re
from collections import Counter

from .llm import Token

LETTERS = ("A", "B", "C", "D", "E")


def mean_token_prob(tokens: list[Token]) -> float:
    """Geometric-mean probability of the generated tokens (works for any task)."""
    if not tokens:
        return 0.0
    return math.exp(sum(t.logprob for t in tokens) / len(tokens))


def min_token_prob(tokens: list[Token]) -> float:
    return math.exp(min(t.logprob for t in tokens)) if tokens else 0.0


def first_answer_token(tokens: list[Token], options=LETTERS) -> int | None:
    for i, t in enumerate(tokens):
        s = t.token.strip().strip("().:").upper()
        if s in options:
            return i
        if s:  # first non-empty token is not an option letter -> stop
            return None
    return None


def option_prob(tokens: list[Token], options=LETTERS) -> tuple[str | None, float]:
    """For multiple-choice answers: probability mass of the chosen letter, renormalised over option letters."""
    i = first_answer_token(tokens, options)
    if i is None:
        return None, 0.0
    mass: dict[str, float] = {}
    for tok, lp in tokens[i].top:
        s = tok.strip().strip("().:").upper()
        if s in options:
            mass[s] = mass.get(s, 0.0) + math.exp(lp)
    chosen = tokens[i].token.strip().strip("().:").upper()
    mass.setdefault(chosen, math.exp(tokens[i].logprob))
    return chosen, mass[chosen] / sum(mass.values())


def yes_prob(tokens: list[Token]) -> float:
    """Verifier score: P(yes) / (P(yes) + P(no)) at the first yes/no token."""
    for t in tokens:
        s = t.token.strip().lower()
        if not s:
            continue
        y = n = 0.0
        for tok, lp in t.top or [(t.token, t.logprob)]:
            k = tok.strip().lower()
            if k.startswith("yes"):
                y += math.exp(lp)
            elif k.startswith("no"):
                n += math.exp(lp)
        if y + n == 0:
            return 0.5
        return y / (y + n)
    return 0.5


def agreement(answers: list[str | None], reference: str | None) -> float:
    """Self-consistency: share of sampled answers equal to the reference answer."""
    if not answers:
        return 0.0
    return sum(a is not None and a == reference for a in answers) / len(answers)


def majority(answers: list[str | None]) -> str | None:
    c = Counter(a for a in answers if a is not None)
    return c.most_common(1)[0][0] if c else None


_LETTER_RE = re.compile(r"\b([A-E])\b")


def parse_letter(text: str) -> str | None:
    t = text.strip().upper()
    if t[:1] in LETTERS and (len(t) == 1 or not t[1:2].isalpha()):
        return t[0]
    m = _LETTER_RE.search(t)
    return m.group(1) if m else None
