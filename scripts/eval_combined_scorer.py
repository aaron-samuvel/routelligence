"""Does combining confidence signals beat the logprob scorer? (Answer on our data: no.)

Compares logprob alone with simple combinations and a cross-fitted logistic regression over
logprob + consistency (+ verifier), using AUROC and calibrated-cascade results on 50 random splits.
Writes results/combined_scorer.json.
"""

from __future__ import annotations

import json

import numpy as np
from common import CHEAP, RESULTS, STRONG, load_table
from evaluate import auroc

from routelligence.calibration import calibrate, losses


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_lr(X, y, iters=500, lr=0.5, l2=1e-2):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
    return w


def crossfit(X, y, k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    out = np.zeros(len(y))
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        out[f] = 1 / (1 + np.exp(-X[f] @ fit_lr(X[tr], y[tr])))
    return out


def cascade(score, cheap_ok, strong_ok, budget, reps=50, seed=1):
    loss = losses(cheap_ok, strong_ok)
    rng, res = np.random.default_rng(seed), []
    for _ in range(reps):
        p = rng.permutation(len(score))
        c, t = p[: len(p) // 2], p[len(p) // 2 :]
        cal = calibrate(score[c], loss[c], budget)
        keep = score[t] >= cal.threshold
        res.append((np.where(keep, cheap_ok[t], strong_ok[t]).mean(), 1 - keep.mean(), (keep & loss[t]).mean()))
    a = np.mean(res, 0)
    return {"accuracy": round(a[0], 4), "escalation_rate": round(a[1], 4), "regret": round(a[2], 4)}


def main():
    df = load_table()
    y = df[f"{CHEAP}|correct"].to_numpy(bool)
    ys = df[f"{STRONG}|correct"].to_numpy(bool)
    lp, co, ve = (df[c].to_numpy(float) for c in (f"{CHEAP}|logprob", "cheap|consistency", "cheap|verifier"))
    one = np.ones_like(lp)
    scores = {
        "logprob": lp,
        "mean(logprob, consistency)": (lp + co) / 2,
        "logprob x consistency": lp * co,
        "min(logprob, consistency)": np.minimum(lp, co),
        "mean(all three)": (lp + co + ve) / 3,
        "logistic(logprob, consistency) 5-fold": crossfit(np.c_[one, logit(lp), co], y),
        "logistic(all three) 5-fold": crossfit(np.c_[one, logit(lp), co, ve], y),
    }
    out = {"questions": int(len(df)), "note": "extra cheap calls: consistency +3, verifier +1", "scorers": {}}
    for name, s in scores.items():
        out["scorers"][name] = {
            "auroc": round(float(auroc(s, y)), 4),
            **{f"eps_{b}": cascade(s, y, ys, b) for b in (0.02, 0.05, 0.1)},
        }
        print(name, out["scorers"][name])
    (RESULTS / "combined_scorer.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
