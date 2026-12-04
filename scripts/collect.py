"""Run every model / scorer once over the benchmark and record outputs (resumable JSONL).

Records, per question: greedy answers of each model with logprobs, k sampled cheap answers
(self-consistency) and a cheap-model verifier judgement.  All routing strategies are then
evaluated offline from these REAL recorded outputs (scripts/evaluate.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from routelligence.llm import LLMClient  # noqa: E402
from routelligence.prompts import VERIFIER_TEMPLATE  # noqa: E402
from routelligence.scorers import option_prob, parse_letter  # noqa: E402


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["qid"], r["task"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "arc.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "records.jsonl"))
    ap.add_argument("--models", default="qwen2.5:0.5b,llama3.2:1b,llama3.2:3b")
    ap.add_argument("--cheap", default="qwen2.5:0.5b")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--url", default="http://127.0.0.1:11434/v1")
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    out = Path(a.out)
    done = done_keys(out)
    cli = LLMClient(a.url)
    f = out.open("a")

    def write(qid, task, comp, **extra):
        rec = {"qid": qid, "task": task, **comp.to_dict(), **extra}
        f.write(json.dumps(rec) + "\n")
        f.flush()

    for model in a.models.split(","):
        tasks = ["greedy"]
        if model == a.cheap:
            tasks += [f"sample{k}" for k in range(a.samples)] + ["verify"]
        for i, r in enumerate(df.itertuples()):
            msgs = [{"role": "user", "content": r.prompt}]
            for task in tasks:
                key = f"{model}|{task}"
                if (r.qid, key) in done:
                    continue
                if task == "greedy":
                    c = cli.chat(model, msgs, max_tokens=4, temperature=0, extra={"seed": 0})
                elif task.startswith("sample"):
                    c = cli.chat(model, msgs, max_tokens=4, temperature=0.8, extra={"seed": 100 + int(task[6:])})
                else:  # verifier on the cheap model's greedy answer
                    g = [json.loads(x) for x in out.read_text().splitlines() if f'"{r.qid}"' in x]
                    g = next(x for x in g if x["task"] == f"{model}|greedy")
                    ans = parse_letter(g["text"]) or g["text"].strip()
                    vmsg = VERIFIER_TEMPLATE.format(prompt=r.prompt, answer=ans)
                    c = cli.chat(model, [{"role": "user", "content": vmsg}], max_tokens=2, temperature=0)
                from routelligence.llm import Token

                toks = [Token(*t) for t in [[x.token, x.logprob, x.top] for x in c.tokens]]
                letter, conf = option_prob(toks)
                write(r.qid, key, c, letter=letter or parse_letter(c.text), opt_conf=conf)
            if i % 50 == 0:
                print(model, i, flush=True)
    f.close()


if __name__ == "__main__":
    main()
