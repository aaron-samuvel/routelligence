"""Copy REAL measured results into site/ for GitHub Pages (no numbers typed by hand)."""

from __future__ import annotations

import json
import shutil

import pandas as pd
from common import RESULTS, ROOT, load_table

SITE = ROOT / "site"


def nan_to_none(x):
    """Browsers reject NaN in JSON; map NaN/inf-like missing values to null."""
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [nan_to_none(v) for v in x]
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, float) and x in (float("inf"), float("-inf")):
        return 1e9 if x > 0 else -1e9  # the page shows values > 1e8 as "∞"
    return x


def replay_rows() -> list[dict]:
    """The recorded live requests (cascade phase + chain pass 2) for the page's replay demo."""
    r = pd.read_csv(RESULTS / "bench_live_requests.csv")
    try:  # question text of the fresh held-out questions (HF datasets cache)
        from bench_proxy import fresh_questions

        fq = fresh_questions(0, 0).set_index("qid")["prompt"]
        qtext = {k: v.split("\n")[0][:220] for k, v in fq.items()}
    except Exception:  # noqa: BLE001 - offline: show the id only
        qtext = {}
    rows = []
    for ph in ("cascade", "chain_pass2"):
        for x in r[r.phase == ph].itertuples():
            rows.append(
                {
                    "phase": ph,
                    "qid": x.qid,
                    "split": x.split,
                    "question": qtext.get(x.qid, x.qid),
                    "route": x.route,
                    "confidence": None if pd.isna(x.confidence) else round(float(x.confidence), 4),
                    "answered_by": x.answered_by,
                    "reply": str(x.text)[:40],
                    "answer": x.answer,
                    "correct": bool(x.correct),
                    "ms": round(float(x.client_ms), 1),
                    "cache": "" if pd.isna(x.cache) else x.cache,
                }
            )
    return rows


def main():
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "assets").mkdir(parents=True, exist_ok=True)
    for png in (RESULTS / "charts").glob("*.png"):
        shutil.copy(png, SITE / "assets" / png.name)
    clean = lambda d: d.round(4).astype(object).where(d.notna(), None).to_dict("records")  # noqa: E731
    out = {
        "datasets": json.loads((RESULTS / "datasets.json").read_text()),
        "summary": json.loads((RESULTS / "summary.json").read_text()),
        "cascade_summary": clean(pd.read_csv(RESULTS / "cascade_summary.csv")),
        "strategies": clean(pd.read_csv(RESULTS / "strategies.csv")),
        "sweep": clean(pd.read_csv(RESULTS / "threshold_sweep.csv")),
    }
    t = load_table()
    cols = [
        "qid",
        "split",
        "answer",
        "qwen2.5:0.5b|letter",
        "qwen2.5:0.5b|logprob",
        "qwen2.5:0.5b|ms",
        "llama3.2:3b|letter",
        "llama3.2:3b|ms",
    ]
    q = pd.read_csv(ROOT / "data" / "arc.csv").set_index("qid")
    t = t[cols].copy()
    t["question"] = [q.loc[x, "question"] for x in t.qid]
    out["questions"] = clean(t)
    for name in ("bench_live_summary.json", "bench_summary.json"):  # prefer the fresh held-out live run
        if (RESULTS / name).exists():
            out["bench"] = json.loads((RESULTS / name).read_text())
            break
    if (RESULTS / "combined_scorer.json").exists():
        out["combined_scorer"] = json.loads((RESULTS / "combined_scorer.json").read_text())
    if (RESULTS / "live_feature_check.json").exists():
        out["live_checks"] = json.loads((RESULTS / "live_feature_check.json").read_text())
    if (RESULTS / "bench_live_requests.csv").exists():
        out["replay"] = replay_rows()
    (SITE / "data" / "results.json").write_text(json.dumps(nan_to_none(out), default=str, allow_nan=False))
    print("site data:", {k: len(v) if isinstance(v, list) else "obj" for k, v in out.items()})


if __name__ == "__main__":
    main()
