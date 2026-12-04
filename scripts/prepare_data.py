"""Download a small, CPU-friendly benchmark with checkable answers: ARC-Easy + ARC-Challenge (test splits)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from routelligence.prompts import mc_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-split", type=int, default=250, help="questions sampled per ARC split")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    from datasets import load_dataset

    rows, info = [], {}
    for cfg in ("ARC-Easy", "ARC-Challenge"):
        d = load_dataset("allenai/ai2_arc", cfg, split="test").to_pandas()
        full = len(d)
        d = d.sample(n=min(a.per_split, full), random_state=a.seed)
        info[cfg] = {
            "source": f"huggingface:allenai/ai2_arc/{cfg}[test]",
            "full_size": int(full),
            "sampled": int(len(d)),
        }
        for r in d.itertuples():
            labels = list(r.choices["label"])
            texts = list(r.choices["text"])
            # some ARC items use 1-4 instead of A-D: normalise to letters
            letters = [chr(65 + i) for i in range(len(labels))]
            key = letters[labels.index(r.answerKey)]
            rows.append(
                {
                    "qid": r.id,
                    "split": cfg,
                    "question": r.question,
                    "answer": key,
                    "n_options": len(labels),
                    "prompt": mc_prompt(r.question, letters, texts),
                }
            )
    df = pd.DataFrame(rows)
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "arc.csv", index=False)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "datasets.json").write_text(json.dumps(info, indent=2))
    print(info, len(df))


if __name__ == "__main__":
    main()
