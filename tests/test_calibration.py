import math

import numpy as np
import pytest

from routelligence.calibration import CalibrationTable, calibrate, clopper_pearson_upper, losses, wilson_upper


def test_cp_closed_form_and_edges():
    assert clopper_pearson_upper(0, 50) == pytest.approx(1 - 0.05 ** (1 / 50))
    assert clopper_pearson_upper(3, 3) == 1.0 and clopper_pearson_upper(0, 0) == 1.0
    assert wilson_upper(2, 100) > 0.02


def test_losses_regret_vs_error():
    cc = [True, False, False, True]
    sc = [True, True, False, False]
    assert losses(cc, sc).tolist() == [False, True, False, False]
    assert losses(cc, sc, "error").tolist() == [False, True, True, False]
    with pytest.raises(ValueError):
        losses(cc, sc, "nope")


def _synth(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    conf = rng.random(n)
    cheap_ok = rng.random(n) < conf  # higher confidence -> more often right
    strong_ok = rng.random(n) < 0.85
    return conf, losses(cheap_ok, strong_ok)


@pytest.mark.parametrize("budget", [0.01, 0.02, 0.05, 0.1])
def test_calibrate_meets_budget(budget):
    s, lk = _synth()
    c = calibrate(s, lk, budget)
    assert c.feasible and c.upper_bound <= budget
    assert ((s >= c.threshold) & lk).mean() <= budget


def test_looser_budget_escalates_less():
    s, lk = _synth()
    assert calibrate(s, lk, 0.1).escalation_rate <= calibrate(s, lk, 0.01).escalation_rate


def test_infeasible_means_always_escalate():
    s = np.ones(20)
    lk = np.ones(20, dtype=bool)
    c = calibrate(s, lk, 0.01)
    assert not c.feasible and c.threshold == math.inf and c.escalation_rate == 1.0


def test_validation():
    with pytest.raises(ValueError):
        calibrate([], [], 0.1)


def test_table_roundtrip_infinity(tmp_path):
    t = CalibrationTable("a", "b", "logprob")
    s, lk = _synth()
    t.budgets["0.05"] = calibrate(s, lk, 0.05).to_dict()
    t.budgets["0.001"] = calibrate(np.ones(5), np.ones(5, dtype=bool), 0.001).to_dict()
    t.save(tmp_path / "c.json")
    t2 = CalibrationTable.load(tmp_path / "c.json")
    assert t2.threshold(0.05) == t.threshold(0.05)
    assert t2.threshold(0.001) >= 1e9  # infinity stored as 1e9 -> always escalate
    assert t2.threshold(0.07) == t2.threshold(0.05)  # fall back to strictest not-looser budget
    assert t2.threshold(0.0001) is None
