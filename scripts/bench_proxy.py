"""Live end-to-end benchmark through the RUNNING Routelligence proxy (real Ollama models on CPU).

Phases on the same N held-out ARC questions:
  cheap_only  : model=<cheap>  (pass-through)
  strong_only : model=<strong> (pass-through)
  cascade     : model=auto with X-Routelligence-Error-Budget
  chain (opt) : model=auto through VeraCache (--chain-url), sent twice -> 2nd pass served by the cache
"""

from __future__ import annotations

import argparse
import json
import time

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import DATA, RESULTS  # noqa: E402

from routelligence.scorers import parse_letter  # noqa: E402


def fresh_questions(n: int, seed: int) -> pd.DataFrame:
    """ARC test questions that are not in data/arc.csv, i.e. never seen by collect/evaluate/calibration."""
    from datasets import load_dataset

    from routelligence.prompts import mc_prompt

    used = set(pd.read_csv(DATA / "arc.csv").qid)
    rows = []
    for cfg in ("ARC-Easy", "ARC-Challenge"):
        d = load_dataset("allenai/ai2_arc", cfg, split="test").to_pandas()
        d = d[~d.id.isin(used)]
        for r in d.itertuples():
            labels, texts = list(r.choices["label"]), list(r.choices["text"])
            letters = [chr(65 + i) for i in range(len(labels))]
            rows.append(
                {
                    "qid": r.id,
                    "split": cfg,
                    "answer": letters[labels.index(r.answerKey)],
                    "prompt": mc_prompt(r.question, letters, texts),
                }
            )
    return pd.DataFrame(rows)


def ask(c, url, model, prompt, headers=None):
    t = time.perf_counter()
    r = c.post(
        f"{url}/v1/chat/completions",
        headers=headers or {},
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 4, "temperature": 0},
    )
    ms = (time.perf_counter() - t) * 1000
    r.raise_for_status()
    j = r.json()
    info = j.get("routelligence") or {}
    return {
        "client_ms": ms,
        "text": j["choices"][0]["message"]["content"],
        "answered_by": j.get("model"),
        "route": info.get("route"),
        "confidence": info.get("confidence"),
        "tokens_by_model": json.dumps(info.get("tokens_by_model") or {}),
        "cache": r.headers.get("x-veracache", ""),
        "usage_tokens": (j.get("usage") or {}).get("total_tokens", 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--chain-url", default="", help="VeraCache URL whose upstream is this Routelligence")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--budget", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="sample ARC test questions NOT in data/arc.csv (never used for calibration)",
    )
    ap.add_argument("--out", default="bench", help="output prefix in results/")
    a = ap.parse_args()
    q = fresh_questions(a.n, a.seed) if a.fresh else pd.read_csv(DATA / "arc.csv")
    q = pd.concat([g.sample(n=a.n // 2, random_state=a.seed) for _, g in q.groupby("split")]).reset_index(drop=True)
    c = httpx.Client(timeout=600)
    h = c.get(f"{a.url}/health").json()
    print("health", h)
    phases = [
        ("cheap_only", h["cheap_model"], {}),
        ("strong_only", h["strong_model"], {}),
        ("cascade", "auto", {"X-Routelligence-Error-Budget": str(a.budget)}),
    ]
    rows = []
    for name, model, hdr in phases:
        t0 = time.perf_counter()
        for r in q.itertuples():
            x = ask(c, a.url, model, r.prompt, hdr)
            x.update(phase=name, qid=r.qid, split=r.split, answer=r.answer, correct=parse_letter(x["text"]) == r.answer)
            rows.append(x)
        print(name, "done in", round(time.perf_counter() - t0, 1), "s", flush=True)
    if a.chain_url:
        c.delete(f"{a.chain_url}/admin/cache")
        for p in ("chain_pass1", "chain_pass2"):
            for r in q.itertuples():
                x = ask(c, a.chain_url, "auto", r.prompt)
                x.update(
                    phase=p, qid=r.qid, split=r.split, answer=r.answer, correct=parse_letter(x["text"]) == r.answer
                )
                rows.append(x)
            print(p, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{a.out}_requests.csv", index=False)
    summ = {"n_questions": len(q), "budget": a.budget, "held_out_fresh": a.fresh, "health": h, "phases": {}}
    for p, g in df.groupby("phase", sort=False):
        s = {
            "accuracy": float(g.correct.mean()),
            "latency_p50_ms": float(np.percentile(g.client_ms, 50)),
            "latency_p95_ms": float(np.percentile(g.client_ms, 95)),
            "total_s": float(g.client_ms.sum() / 1000),
            "by_split_accuracy": g.groupby("split").correct.mean().to_dict(),
        }
        if p in ("cascade", "chain_pass1", "chain_pass2"):
            s["escalation_rate"] = float((g.route == "escalated").mean())
            s["routes"] = g.route.fillna("cache").value_counts().to_dict()
        if p.startswith("chain"):
            s["cache_status"] = g.cache.value_counts().to_dict()
        summ["phases"][p] = s
    (RESULTS / f"{a.out}_summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps(summ["phases"], indent=1, default=float))

    fig, ax = plt.subplots(figsize=(7, 4))
    ph = [p for p in summ["phases"]]
    ax.boxplot([df[df.phase == p].client_ms for p in ph], tick_labels=ph)
    ax.set_yscale("log")
    ax.set_ylabel("end-to-end latency per request (ms, log)")
    ax.set_title(f"Live proxy latency, {len(q)} ARC questions, CPU only", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "charts" / ("live_latency.png" if a.out == "bench" else f"live_latency_{a.out}.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
