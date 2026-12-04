"""Routelligence command-line tool.

    python -m routelligence.cli stats | health | policy
    python -m routelligence.cli ask "question" [--stream] [--budget 0.01] [--max-cost-usd 0.0001] [--force cheap|strong]
    python -m routelligence.cli policy-check examples/policy.yaml [--prompt "text"]
    python -m routelligence.cli reload-policy
    python -m routelligence.cli calibrate logs.csv --cheap qwen2.5:0.5b --strong llama3.2:3b [--scorer logprob]
        (CSV columns: confidence, cheap_correct, strong_correct; one row per labelled request)

Environment: ROUTELLIGENCE_URL (default http://127.0.0.1:8100), ROUTELLIGENCE_API_KEY, ROUTELLIGENCE_ADMIN_TOKEN.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import httpx


def _print(obj):
    print(json.dumps(obj, indent=2, default=str))


def _truthy(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y")


def calibrate_csv(
    path: str,
    out: str,
    cheap: str,
    strong: str,
    scorer: str,
    budgets: list[float],
    confidence: float = 0.95,
    target: str = "regret",
) -> dict:
    from .calibration import CalibrationTable, _bkey, calibrate, losses

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = {"confidence", "cheap_correct", "strong_correct"}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f"CSV needs columns {sorted(need)}")
    s = [float(r["confidence"]) for r in rows]
    loss = losses([_truthy(r["cheap_correct"]) for r in rows], [_truthy(r["strong_correct"]) for r in rows], target)
    table = CalibrationTable(cheap, strong, scorer, confidence, target, source=path)
    for b in budgets:
        table.budgets[_bkey(b)] = calibrate(s, loss, b, confidence, target=target).to_dict()
    table.save(out)
    return {
        "rows": len(rows),
        "thresholds": {
            k: (None if v["threshold"] == float("inf") else v["threshold"]) for k, v in table.budgets.items()
        },
        "escalation_rate_on_calibration_set": {k: round(v["escalation_rate"], 4) for k, v in table.budgets.items()},
        "feasible": {k: v["feasible"] for k, v in table.budgets.items()},
        "written": out,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="routelligence", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--url", default=os.getenv("ROUTELLIGENCE_URL", "http://127.0.0.1:8100"))
    ap.add_argument("--api-key", default=os.getenv("ROUTELLIGENCE_API_KEY", ""))
    ap.add_argument("--admin-token", default=os.getenv("ROUTELLIGENCE_ADMIN_TOKEN", os.getenv("ADMIN_TOKEN", "")))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    sub.add_parser("health")
    sub.add_parser("policy")
    sub.add_parser("reload-policy")
    p = sub.add_parser("ask")
    p.add_argument("prompt")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--budget", type=float, help="X-Routelligence-Error-Budget")
    p.add_argument("--max-cost-usd", type=float, help="X-Routelligence-Max-Cost-Usd")
    p.add_argument("--max-latency-ms", type=float, help="X-Routelligence-Max-Latency-Ms")
    p.add_argument("--force", choices=["cheap", "strong"])
    p.add_argument("--max-tokens", type=int, default=256)
    p = sub.add_parser("policy-check")
    p.add_argument("file")
    p.add_argument("--prompt", action="append", default=[], help="show which rule each prompt hits")
    p = sub.add_parser("calibrate")
    p.add_argument("csv")
    p.add_argument("--cheap", required=True)
    p.add_argument("--strong", required=True)
    p.add_argument("--scorer", default="logprob")
    p.add_argument("--budgets", default="0.01,0.02,0.05,0.1")
    p.add_argument("--target", default="regret", choices=["regret", "error"])
    p.add_argument("--out", default="results/calibration.json")
    a = ap.parse_args(argv)

    if a.cmd == "policy-check":
        from .policy import PolicyError, load_policy

        try:
            pol = load_policy(a.file)
        except PolicyError as ex:
            print(f"INVALID: {ex}", file=sys.stderr)
            return 1
        out = {"valid": True, **pol.describe()}
        if a.prompt:
            out["tests"] = {q: pol.decide(q).name for q in a.prompt}
        _print(out)
        return 0
    if a.cmd == "calibrate":
        _print(
            calibrate_csv(
                a.csv, a.out, a.cheap, a.strong, a.scorer, [float(x) for x in a.budgets.split(",")], target=a.target
            )
        )
        return 0

    h = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    adm = {"X-Admin-Token": a.admin_token} if a.admin_token else {}
    c = httpx.Client(base_url=a.url.rstrip("/"), timeout=600)
    try:
        if a.cmd == "stats":
            r = c.get("/metrics")
        elif a.cmd == "health":
            r = c.get("/health")
        elif a.cmd == "policy":
            r = c.get("/admin/policy", headers=adm)
        elif a.cmd == "reload-policy":
            r = c.post("/admin/policy/reload", headers=adm)
        else:  # ask
            hh = dict(h)
            for flag, name in (
                ("budget", "Error-Budget"),
                ("max_cost_usd", "Max-Cost-Usd"),
                ("max_latency_ms", "Max-Latency-Ms"),
                ("force", "Force"),
            ):
                if getattr(a, flag) is not None:
                    hh[f"X-Routelligence-{name}"] = str(getattr(a, flag))
            body = {
                "model": "auto",
                "messages": [{"role": "user", "content": a.prompt}],
                "max_tokens": a.max_tokens,
                "stream": a.stream,
            }
            if a.stream:
                with c.stream("POST", "/v1/chat/completions", json=body, headers=hh) as r:
                    if r.status_code != 200:
                        r.read()
                        print(r.text, file=sys.stderr)
                        return 1
                    info = {}
                    for line in r.iter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            d = json.loads(line[6:])
                            for ch in d.get("choices") or []:
                                print((ch.get("delta") or {}).get("content") or "", end="", flush=True)
                            info = d.get("routelligence") or info
                    print()
                    print(json.dumps(info), file=sys.stderr)
                return 0
            r = c.post("/v1/chat/completions", json=body, headers=hh)
            if r.status_code == 200:
                j = r.json()
                print(j["choices"][0]["message"]["content"])
                print(json.dumps(j.get("routelligence")), file=sys.stderr)
                return 0
        if r.status_code >= 400:
            print(r.text, file=sys.stderr)
            return 1
        _print(r.json())
        return 0
    except httpx.HTTPError as ex:
        print(f"cannot reach Routelligence at {a.url}: {ex}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
