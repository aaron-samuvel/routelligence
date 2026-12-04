import math

import pytest

from routelligence.llm import Token
from routelligence.scorers import (
    agreement,
    first_answer_token,
    majority,
    mean_token_prob,
    min_token_prob,
    option_prob,
    parse_letter,
    yes_prob,
)


def T(tok, p, top=None):
    return Token(tok, math.log(p), [(a, math.log(b)) for a, b in (top or [(tok, p)])])


def test_option_prob_renormalises_over_letters():
    toks = [T("B", 0.4, [("B", 0.4), ("D", 0.2), ("The", 0.3), ("A", 0.1)]), T(")", 0.9)]
    letter, p = option_prob(toks)
    assert letter == "B" and p == pytest.approx(0.4 / 0.7)


def test_option_prob_non_letter_answer():
    assert option_prob([T("The", 0.5)]) == (None, 0.0)
    assert first_answer_token([T(" ", 0.9), T(" C", 0.5)]) == 1


def test_token_probs():
    toks = [T("a", 0.5), T("b", 0.125)]
    assert mean_token_prob(toks) == pytest.approx(0.25)
    assert min_token_prob(toks) == pytest.approx(0.125)
    assert mean_token_prob([]) == 0.0


def test_yes_prob():
    assert yes_prob([T("Yes", 0.6, [("Yes", 0.6), ("No", 0.2)])]) == pytest.approx(0.75)
    assert yes_prob([T("Maybe", 0.6, [("Maybe", 0.6)])]) == 0.5


def test_agreement_and_majority():
    assert agreement(["A", "A", "B"], "A") == pytest.approx(2 / 3)
    assert agreement([], "A") == 0.0
    assert majority(["C", None, "C", "A"]) == "C"


@pytest.mark.parametrize("text,exp", [("B", "B"), ("C) water", "C"), ("The answer is D.", "D"), ("none", None)])
def test_parse_letter(text, exp):
    assert parse_letter(text) == exp
