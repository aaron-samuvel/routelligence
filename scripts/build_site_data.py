"""Copy REAL measured results into site/ for GitHub Pages (no numbers typed by hand)."""

from __future__ import annotations

import json
import shutil

import pandas as pd
from common import RESULTS, ROOT, load_table

SITE = ROOT / "site"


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
    if (RESULTS / "bench_summary.json").exists():
        out["bench"] = json.loads((RESULTS / "bench_summary.json").read_text())
    (SITE / "data" / "results.json").write_text(json.dumps(out, default=str))
    print("site data:", {k: len(v) if isinstance(v, list) else "obj" for k, v in out.items()})


if __name__ == "__main__":
    main()
