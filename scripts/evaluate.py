"""Offline evaluation of routing strategies from REAL recorded model outputs (data/records.jsonl).

Strategies: cheap-only, mid-only, strong-only, random routing (matched escalation rate),
oracle router, and calibrated cascades (logprob / self-consistency / verifier scorers,
0.5b->3b and 1b->3b) at error budgets 1/2/5/10 %, evaluated on 50 random 50/50 splits.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import CHEAP, MID, PARAMS_B, PRICE, RESULTS, STRONG, load_table  # noqa: E402

from routelligence.calibration import CalibrationTable, _bkey, calibrate, losses  # noqa: E402

BUDGETS = [0.01, 0.02, 0.05, 0.10]
REPS = 50


def cascade_costs(df, cheap, strong, scorer):
    """Per-question cost arrays if kept on cheap vs escalated (escalation pays for both)."""
    extra_t = df.get(f"cheap|{scorer}_tokens", 0) if scorer in ("consistency", "verifier") else 0
    extra_ms = df.get(f"cheap|{scorer}_ms", 0) if scorer in ("consistency", "verifier") else 0
    ct, sm = df[f"{cheap}|tokens"] + extra_t, df[f"{strong}|tokens"]
    keep = {
        "tokens": ct,
        "ms": df[f"{cheap}|ms"] + extra_ms,
        "usd": ct * PRICE[cheap] / 1e6,
        "compute": ct * PARAMS_B[cheap],
    }
    esc = {
        "tokens": keep["tokens"] + sm,
        "ms": keep["ms"] + df[f"{strong}|ms"],
        "usd": keep["usd"] + sm * PRICE[strong] / 1e6,
        "compute": keep["compute"] + sm * PARAMS_B[strong],
    }
    return keep, esc


def single_model(df, m):
    t = df[f"{m}|tokens"]
    return {
        "accuracy": df[f"{m}|correct"].mean(),
        "escalation_rate": np.nan,
        "tokens": t.mean(),
        "ms": df[f"{m}|ms"].mean(),
        "usd_per_1k_req": (t * PRICE[m] / 1e6).mean() * 1000,
        "compute": (t * PARAMS_B[m]).mean(),
    }


def apply(df, keep_mask, keep, esc, cheap, strong):
    correct = np.where(keep_mask, df[f"{cheap}|correct"], df[f"{strong}|correct"])
    pick = lambda k: np.where(keep_mask, keep[k], esc[k]).mean()  # noqa: E731
    return {
        "accuracy": correct.mean(),
        "escalation_rate": 1 - keep_mask.mean(),
        "tokens": pick("tokens"),
        "ms": pick("ms"),
        "usd_per_1k_req": pick("usd") * 1000,
        "compute": pick("compute"),
        "regret": (keep_mask & ~df[f"{cheap}|correct"].to_numpy() & df[f"{strong}|correct"].to_numpy()).mean(),
    }


def auroc(score, label):
    s, y = np.asarray(score), np.asarray(label, dtype=bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def main():
    df = load_table().reset_index(drop=True)
    print("questions with complete records:", len(df))
    rng = np.random.default_rng(7)
    rows = []
    for m, name in ((CHEAP, "cheap_only_0.5b"), (MID, "mid_only_1b"), (STRONG, "strong_only_3b")):
        rows.append({"strategy": name, "budget": np.nan, **single_model(df, m)})
        for sp, g in df.groupby("split"):
            rows.append({"strategy": f"{name}[{sp}]", "budget": np.nan, **single_model(g, m)})

    cascades = [
        (CHEAP, STRONG, "logprob", f"{CHEAP}|logprob"),
        (CHEAP, STRONG, "consistency", "cheap|consistency"),
        (CHEAP, STRONG, "verifier", "cheap|verifier"),
        (MID, STRONG, "logprob", f"{MID}|logprob"),
    ]
    # scorer quality: AUROC for predicting that the cheap answer is correct
    aur = {f"{c}->{s}:{sc}": auroc(df[col], df[f"{c}|correct"]) for c, s, sc, col in cascades}
    print("AUROC", aur)

    split_rows, cal_tables = [], {}
    for cheap, strong, scorer, col in cascades:
        keep, esc = cascade_costs(df, cheap, strong, scorer)
        lk = losses(df[f"{cheap}|correct"], df[f"{strong}|correct"], "regret")
        for b in BUDGETS:
            for rep in range(REPS):
                idx = rng.permutation(len(df))
                cal, test = idx[: len(df) // 2], idx[len(df) // 2 :]
                c = calibrate(df[col].to_numpy()[cal], lk[cal], b)
                t = df.iloc[test]
                km = (t[col] >= c.threshold).to_numpy()
                kt = {k: v.iloc[test].to_numpy() if hasattr(v, "iloc") else v for k, v in keep.items()}
                et = {k: v.iloc[test].to_numpy() if hasattr(v, "iloc") else v for k, v in esc.items()}
                res = apply(t, km, kt, et, cheap, strong)
                # random routing with the same escalation rate on the same test half
                rr = []
                for _ in range(20):
                    rk = rng.random(len(t)) >= res["escalation_rate"]
                    rr.append(apply(t, rk, kt, et, cheap, strong))
                split_rows.append(
                    {
                        "cascade": f"{cheap}->{strong}",
                        "scorer": scorer,
                        "budget": b,
                        "rep": rep,
                        "threshold": c.threshold,
                        "feasible": c.feasible,
                        **res,
                        "strong_acc_test": t[f"{strong}|correct"].mean(),
                        "violated": res["regret"] > b,
                        **{
                            f"random_{k}": np.mean([r[k] for r in rr])
                            for k in ("accuracy", "usd_per_1k_req", "ms", "compute")
                        },
                    }
                )
        if (cheap, strong) == (CHEAP, STRONG):
            tab = CalibrationTable(cheap, strong, scorer, source=f"ARC-Easy+Challenge, {len(df)} questions")
            for b in BUDGETS:
                tab.budgets[_bkey(b)] = calibrate(df[col], lk, b).to_dict()
            cal_tables[(cheap, scorer)] = tab
            tab.save(RESULTS / f"calibration_{cheap.replace(':', '-')}_{scorer}.json")
    cal_tables[(CHEAP, "logprob")].save(RESULTS / "calibration.json")  # default used by the proxy

    sp = pd.DataFrame(split_rows)
    sp.to_csv(RESULTS / "cascade_splits.csv", index=False)
    agg = (
        sp.groupby(["cascade", "scorer", "budget"])
        .agg(
            threshold=("threshold", "mean"),
            feasible=("feasible", "mean"),
            accuracy=("accuracy", "mean"),
            strong_accuracy=("strong_acc_test", "mean"),
            escalation_rate=("escalation_rate", "mean"),
            regret=("regret", "mean"),
            regret_p95=("regret", lambda x: np.percentile(x, 95)),
            violation_rate=("violated", "mean"),
            usd_per_1k_req=("usd_per_1k_req", "mean"),
            ms=("ms", "mean"),
            compute=("compute", "mean"),
            random_accuracy=("random_accuracy", "mean"),
            random_usd_per_1k_req=("random_usd_per_1k_req", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(RESULTS / "cascade_summary.csv", index=False)
    print(agg.round(4).to_string())

    # oracle (escalate exactly when the cheap answer is wrong) - upper bound on routing
    keep, esc = cascade_costs(df, CHEAP, STRONG, "logprob")
    orc = apply(df, df[f"{CHEAP}|correct"].to_numpy(), keep, esc, CHEAP, STRONG)
    rows.append({"strategy": "oracle_router_0.5b->3b", **orc})
    for _, r in agg.iterrows():
        if r.cascade == f"{CHEAP}->{STRONG}" or r.scorer == "logprob":
            rows.append(
                {
                    "strategy": f"cascade_{r.cascade}_{r.scorer}",
                    "budget": r.budget,
                    "accuracy": r.accuracy,
                    "escalation_rate": r.escalation_rate,
                    "usd_per_1k_req": r.usd_per_1k_req,
                    "ms": r.ms,
                    "compute": r.compute,
                    "regret": r.regret,
                }
            )
            rows.append(
                {
                    "strategy": f"random_matched_{r.cascade}_{r.scorer}",
                    "budget": r.budget,
                    "accuracy": r.random_accuracy,
                    "escalation_rate": r.escalation_rate,
                    "usd_per_1k_req": r.random_usd_per_1k_req,
                }
            )
    st = pd.DataFrame(rows)
    st.to_csv(RESULTS / "strategies.csv", index=False)

    # full threshold sweep (descriptive, all questions) -> accuracy vs cost curves
    sweep = []
    for cheap, strong, scorer, col in cascades:
        keep, esc = cascade_costs(df, cheap, strong, scorer)
        for t in np.round(np.arange(0, 1.001, 0.02), 2):
            km = (df[col] >= t).to_numpy()
            sweep.append(
                {
                    "cascade": f"{cheap}->{strong}",
                    "scorer": scorer,
                    "threshold": t,
                    **apply(df, km, keep, esc, cheap, strong),
                }
            )
    sw = pd.DataFrame(sweep)
    sw.to_csv(RESULTS / "threshold_sweep.csv", index=False)

    singles = {m: single_model(df, m) for m in (CHEAP, MID, STRONG)}
    for xk, xl, fn in (
        ("usd_per_1k_req", "estimated cost, USD per 1k requests (ASSUMED prices)", "cost_vs_accuracy_usd.png"),
        ("ms", "mean measured latency per request (ms, CPU)", "cost_vs_accuracy_latency.png"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for (cas, sc), g in sw.groupby(["cascade", "scorer"]):
            ax.plot(g[xk], g.accuracy, "-", lw=1.2, label=f"cascade {cas} ({sc}) sweep")
        for m, s in singles.items():
            ax.scatter(s[xk], s["accuracy"], s=60, marker="*", zorder=5)
            ax.annotate(m, (s[xk], s["accuracy"]), fontsize=8, xytext=(4, -10), textcoords="offset points")
        c = agg[(agg.cascade == f"{CHEAP}->{STRONG}") & (agg.scorer == "logprob")]
        ax.scatter(c[xk], c.accuracy, color="k", zorder=6, s=25, label="calibrated ε=1/2/5/10 % (test mean)")
        if xk == "usd_per_1k_req":
            ax.scatter(
                c.random_usd_per_1k_req,
                c.random_accuracy,
                marker="x",
                color="red",
                zorder=6,
                label="random routing, same escalation rate",
            )
        ax.set_xlabel(xl)
        ax.set_ylabel("accuracy (ARC, 500 questions)")
        ax.set_title("Routelligence: accuracy vs cost (real recorded outputs)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(RESULTS / "charts" / fn, dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (cas, sc), g in agg.groupby(["cascade", "scorer"]):
        ax.plot(g.budget * 100, g.escalation_rate, "-o", ms=4, label=f"{cas} ({sc})")
    ax.set_xlabel("error budget ε (% max accuracy loss vs strong-only)")
    ax.set_ylabel("share of requests escalated")
    ax.set_title("Escalation rate vs error budget (50 test splits)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "charts" / "escalation_vs_budget.png", dpi=130)
    plt.close(fig)

    summary = {
        "questions": len(df),
        "by_split": df.split.value_counts().to_dict(),
        "auroc": aur,
        "single_models": singles,
        "oracle": orc,
        "price_assumption_usd_per_mtok": PRICE,
        "params_billion": PARAMS_B,
        "calibration_default": {k: v["threshold"] for k, v in cal_tables[(CHEAP, "logprob")].budgets.items()},
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float)[:1500])


if __name__ == "__main__":
    main()
