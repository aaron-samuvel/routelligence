from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from routelligence.llm import Token  # noqa: E402
from routelligence.scorers import agreement, option_prob, yes_prob  # noqa: E402

CHEAP, MID, STRONG = "qwen2.5:0.5b", "llama3.2:1b", "llama3.2:3b"
PARAMS_B = {CHEAP: 0.5, MID: 1.24, STRONG: 3.21}  # parameter counts (billions) for the compute proxy
# ASSUMED example prices, USD per 1M tokens (roughly proportional to size); only for the $ estimate
PRICE = {CHEAP: 0.05, MID: 0.10, STRONG: 0.30}


def toks(rec) -> list[Token]:
    return [Token(t[0], t[1], [tuple(x) for x in t[2]]) for t in rec["tokens"]]


def load_table() -> pd.DataFrame:
    """One row per question with correctness, confidence scores and per-call costs, from REAL records."""
    q = pd.read_csv(DATA / "arc.csv").set_index("qid")
    recs = [json.loads(x) for x in (DATA / "records.jsonl").read_text().splitlines() if x.strip()]
    by = {}
    for r in recs:
        by.setdefault(r["qid"], {})[r["task"]] = r
    rows = []
    for qid, d in by.items():
        if not all(f"{m}|greedy" in d for m in (CHEAP, MID, STRONG)) or f"{CHEAP}|verify" not in d:
            continue
        row = {"qid": qid, "split": q.loc[qid, "split"], "answer": q.loc[qid, "answer"]}
        for m in (CHEAP, MID, STRONG):
            g = d[f"{m}|greedy"]
            letter, conf = option_prob(toks(g))
            letter = letter or g.get("letter")
            row[f"{m}|letter"] = letter
            row[f"{m}|correct"] = letter == row["answer"]
            row[f"{m}|logprob"] = conf
            row[f"{m}|tokens"] = g["prompt_tokens"] + g["completion_tokens"]
            row[f"{m}|ms"] = g["latency_ms"]
        samples = [d[k] for k in sorted(d) if k.startswith(f"{CHEAP}|sample")]
        row["cheap|consistency"] = agreement([s.get("letter") for s in samples], row[f"{CHEAP}|letter"])
        row["cheap|consistency_tokens"] = sum(s["prompt_tokens"] + s["completion_tokens"] for s in samples)
        row["cheap|consistency_ms"] = sum(s["latency_ms"] for s in samples)
        v = d[f"{CHEAP}|verify"]
        row["cheap|verifier"] = yes_prob(toks(v))
        row["cheap|verifier_tokens"] = v["prompt_tokens"] + v["completion_tokens"]
        row["cheap|verifier_ms"] = v["latency_ms"]
        rows.append(row)
    return pd.DataFrame(rows)
