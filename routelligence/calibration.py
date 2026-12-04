"""Error-budget calibration of the escalation threshold (same idea as VeraCache).

A request is answered by the cheap model when its confidence s >= tau, otherwise it is
escalated.  For a labelled calibration set we define a per-request loss

    loss_i(tau) = 1[s_i >= tau  and  cheap answer wrong  and  strong answer right]   ("regret")

i.e. the request lost accuracy *because* it was not escalated.  (Option ``target="error"``
uses 1[s_i >= tau and cheap wrong] instead: absolute wrong answers kept from the cheap model.)

We want the lowest tau (fewest escalations) whose one-sided (1-delta) Clopper-Pearson upper
bound on E[loss] is <= epsilon.  Thresholds are scanned from strict to lenient and the scan
stops at the first failure (fixed-sequence testing, Learn-then-Test style).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm


def clopper_pearson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta.ppf(confidence, k + 1, n - k))


def wilson_upper(k: int, n: int, confidence: float = 0.95) -> float:
    if n <= 0:
        return 1.0
    z = norm.ppf(confidence)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float(min(1.0, (c + m) / d))


BOUNDS = {"clopper_pearson": clopper_pearson_upper, "wilson": wilson_upper}


def losses(cheap_correct, strong_correct, target: str = "regret") -> np.ndarray:
    cc = np.asarray(cheap_correct, dtype=bool)
    sc = np.asarray(strong_correct, dtype=bool)
    if target == "regret":
        return ~cc & sc
    if target == "error":
        return ~cc
    raise ValueError(target)


@dataclass
class Calibration:
    threshold: float
    budget: float
    confidence: float
    method: str
    target: str
    n: int
    n_loss: int
    empirical_loss: float
    upper_bound: float
    escalation_rate: float
    feasible: bool

    def to_dict(self) -> dict:
        return asdict(self)


def default_grid() -> np.ndarray:
    return np.round(np.arange(1.0, -1e-9, -0.01), 2)  # strict -> lenient


def calibrate(
    scores,
    loss_if_kept,
    budget: float,
    confidence: float = 0.95,
    method: str = "clopper_pearson",
    grid=None,
    target: str = "regret",
) -> Calibration:
    """scores: cheap-model confidence; loss_if_kept: bool loss when the cheap answer is kept."""
    s = np.asarray(scores, dtype=np.float64)
    lk = np.asarray(loss_if_kept, dtype=bool)
    if s.size == 0 or s.shape != lk.shape:
        raise ValueError("scores and losses must be non-empty and the same length")
    up = BOUNDS[method]
    grid = np.sort(np.asarray(list(grid) if grid is not None else default_grid()))[::-1]
    best = None
    for t in grid:
        keep = s >= t
        k = int((keep & lk).sum())
        ub = up(k, int(s.size), confidence)
        if ub > budget:
            break
        best = Calibration(
            float(t), budget, confidence, method, target, int(s.size), k, k / s.size, ub, float((~keep).mean()), True
        )
    if best is None:  # cannot meet the budget even at the strictest threshold -> always escalate
        return Calibration(math.inf, budget, confidence, method, target, int(s.size), 0, 0.0, 1.0, 1.0, False)
    return best


def _bkey(b: float) -> str:
    return f"{b:.4f}".rstrip("0").rstrip(".")


@dataclass
class CalibrationTable:
    cheap_model: str
    strong_model: str
    scorer: str
    confidence: float = 0.95
    target: str = "regret"
    budgets: dict[str, dict] = field(default_factory=dict)
    source: str = ""

    def threshold(self, budget: float) -> float | None:
        if _bkey(budget) in self.budgets:
            return float(self.budgets[_bkey(budget)]["threshold"])
        ks = sorted((float(k) for k in self.budgets if float(k) <= budget), reverse=True)
        return float(self.budgets[_bkey(ks[0])]["threshold"]) if ks else None

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        for v in d["budgets"].values():  # JSON has no infinity
            if v["threshold"] == math.inf:
                v["threshold"] = 1e9
        Path(path).write_text(json.dumps(d, indent=2))

    @classmethod
    def load(cls, path) -> CalibrationTable:
        return cls(**json.loads(Path(path).read_text()))
