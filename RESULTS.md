# Routelligence: measured results

All numbers come from real runs recorded in `data/records.jsonl` and `results/`, on an 8-core CPU VM without a GPU, using Ollama
(`qwen2.5:0.5b`, `llama3.2:1b`, `llama3.2:3b`). **Prices are assumptions** used only to turn measured tokens into an illustrative
dollar figure: qwen2.5:0.5b $0.05, llama3.2:1b $0.10, llama3.2:3b $0.30 per 1M tokens. Latency and tokens are measured.

## 1. Offline study: 500 ARC questions

Data: 250 ARC-Easy + 250 ARC-Challenge test questions (allenai/ai2_arc, seed 7), graded by exact letter match.

| Strategy | Accuracy | Escalated | Mean latency | Est. $ / 1k req |
|---|---|---|---|---|
| cheap only: qwen2.5:0.5b | 57.6 % | – | 261 ms | $0.0050 |
| mid only: llama3.2:1b | 44.0 % | – | 467 ms | $0.0096 |
| strong only: llama3.2:3b | 70.4 % | – | 2,701 ms | $0.0284 |
| oracle router 0.5b→3b (upper bound) | 80.6 % | 42.4 % | 1,587 ms | $0.0172 |

### Calibrated cascade qwen2.5:0.5b → llama3.2:3b (logprob scorer)
50 random 50/50 calibrate/test splits. Metrics are on the test half, averaged. "Violation" = share of splits where the test regret exceeded ε.

| ε | τ (mean) | Accuracy | Strong acc. | Escalated | Regret | Violation | Latency | Est. $ / 1k | Random routing, same escalation |
|---|---|---|---|---|---|---|---|---|---|
| 1 % | ∞ (infeasible) | 70.3 % | 70.3 % | 100 % | 0 | 0 % | 2,953 ms | $0.0335 | 70.3 % |
| 2 % | 0.975 | 70.3 % | 70.2 % | 89.4 % | 0.62 % | 2 % | 2,724 ms | $0.0307 | 68.9 % |
| **5 %** | 0.861 | **69.7 %** | 70.5 % | **69.7 %** | 2.62 % | 8 % | **2,251 ms** | **$0.0254** | 66.8 % |
| 10 % | 0.696 | 68.2 % | 70.8 % | 52.6 % | 6.42 % | 0 % | 1,735 ms | $0.0206 | 64.8 % |

At ε = 5 %, the cascade keeps 99 % of the strong model's accuracy (69.7 vs 70.5 %), with 17 % lower latency and about 11 % lower estimated cost.
It also beats random routing at the same escalation rate by 2.9 points. At ε = 1 %, 250 calibration questions are too few to prove any
threshold safe, so the router always escalates. That is the intended conservative behaviour.

Scorer comparison (AUROC for "cheap answer is correct"): **logprob 0.756** (no extra calls), self-consistency 0.711 (+3 cheap calls),
verifier 0.605 (+1 cheap call). Logprob is the default because it is both the best and the cheapest. The 1b → 3b cascade is dominated:
the 1b model is less accurate than the 0.5b one on ARC.

### Negative result: combining scorers (`scripts/eval_combined_scorer.py`)
Mean, product, min and logistic combinations of logprob, consistency and verifier never beat logprob alone (best combined AUROC 0.755 vs 0.756,
with the same accuracy and escalation at every ε). See `results/combined_scorer.json`. Combinations are therefore not shipped.

## 2. Live proxy benchmark: 120 fresh held-out questions

`scripts/bench_proxy.py --fresh --n 120`: ARC test questions **not** in the 500-question calibration set, sent sequentially through the real running
proxy (`ERROR_BUDGET=0.02`, calibrated τ = 0.96). Chain mode = VeraCache (SQLite) in front of Routelligence. File: `results/bench_live_summary.json`.

| Phase | Accuracy | Escalated | p50 latency | p95 latency | Total | Est. $ / 1k req |
|---|---|---|---|---|---|---|
| cheap only | 47.5 % | – | 244 ms | 366 ms | 45.5 s | $0.0051 |
| strong only | 66.7 % | – | 539 ms | 1,025 ms | 84.7 s | $0.0289 |
| **cascade (ε = 2 %)** | **71.7 %** | 78.3 % | 720 ms | 1,145 ms | 83.8 s | $0.0284 |
| chain pass 1: VeraCache → Routelligence (cold cache) | 70.8 % | 78.3 % | 659 ms | 1,360 ms | 85.7 s | $0.0283 |
| chain pass 2: same questions again | 70.8 % | (cached) | **14 ms** | **76 ms** | **7.0 s** | 0 new LLM tokens for 114/120 |

- On unseen questions, the cascade **did not lose accuracy** against the strong model (71.7 % vs 66.7 %; with n = 120 the gap is within noise).
  It answered 21.7 % of requests with the 0.5b model alone. At ε = 2 % the saving is small (−1.7 % est. cost, same total time),
  because the calibrated threshold is strict. A looser budget (ε = 5–10 %) trades a little accuracy for larger savings (see section 1).
- With VeraCache in front, repeated traffic is served in 14 ms p50 (−98 % vs 659 ms) and the total time drops by 92 % (85.7 s → 7.0 s).
  Six prompts were deliberately not cached (`BYPASS`) by VeraCache's time-sensitivity guard.
- Latency in this live run is lower than in the offline study (strong p50 539 ms vs a 2.7 s offline mean), with similar token counts.
  The offline collection ran under different machine load, and the cause of the gap was not isolated. Compare rows within a table, not across tables.

## 3. Live feature check: 59/59 PASS

`scripts/live_feature_check.py` starts real Routelligence instances (and a temporary real VeraCache) on spare ports against real Ollama models
and exercises every documented feature. The latest run passed **59/59** checks: `results/live_feature_check.json`.

Run: 2026-12-04 11:18:26 -0500 (UTC−5), 28.3 s.

| # | Feature | Result |
|---|---|---|
| 1 | /health ok: models present, calibrated, policy loaded, VeraCache reachable | PASS |
| 2 | /live and /ready return 200 | PASS |
| 3 | /v1/models lists 'auto' plus upstream models | PASS |
| 4 | API key required (401 without key) | PASS |
| 5 | wrong API key -> 401 | PASS |
| 6 | cascade answers 'auto' with routing headers + body info | PASS |
| 7 | default ERROR_BUDGET=0.02 uses calibrated threshold 0.96 | PASS |
| 8 | X-Routelligence-Error-Budget: 0.1 -> threshold 0.64 | PASS |
| 9 | X-Routelligence-Threshold: 0 keeps the cheap answer | PASS |
| 10 | X-Routelligence-Force: cheap | PASS |
| 11 | X-Routelligence-Force: strong answered by llama3.2:3b | PASS |
| 12 | strong calls go through VeraCache: MISS then HIT | PASS |
| 13 | VeraCache hit is faster than the miss | PASS |
| 14 | policy rule code-and-math-go-strong -> policy_strong | PASS |
| 15 | policy rule tiny-greetings-stay-cheap -> policy_cheap | PASS |
| 16 | header rule premium-tenant-strict-budget applies error_budget 0.01 (threshold 0.99) | PASS |
| 17 | cost budget caps escalation -> budget_capped | PASS |
| 18 | latency budget caps escalation -> budget_capped | PASS |
| 19 | threshold 1.0 without budgets escalates | PASS |
| 20 | non-routed model name is passed through (direct) | PASS |
| 21 | stream=true returns SSE with routing info and [DONE] | PASS |
| 22 | invalid X-Routelligence-Error-Budget -> 400 | PASS |
| 23 | invalid X-Routelligence-Force -> 400 | PASS |
| 24 | body over MAX_BODY_BYTES -> 413 | PASS |
| 25 | malformed JSON -> 400 | PASS |
| 26 | admin endpoints need X-Admin-Token (403) | PASS |
| 27 | /admin/recent lists routed requests | PASS |
| 28 | /admin/policy describes rules | PASS |
| 29 | /admin/policy/test dry-run | PASS |
| 30 | policy hot reload picks up a new rule | PASS |
| 31 | invalid policy reload rejected, old policy kept | PASS |
| 32 | /metrics JSON: routes, tenants, VeraCache hits, cost estimate | PASS |
| 33 | /metrics/prometheus exposes counters and latency histogram | PASS |
| 34 | /dashboard serves HTML | PASS |
| 35 | CLI health | PASS |
| 36 | CLI stats | PASS |
| 37 | CLI ask --budget | PASS |
| 38 | CLI ask --stream | PASS |
| 39 | CLI policy (admin) | PASS |
| 40 | CLI reload-policy | PASS |
| 41 | CLI policy-check shows the matching rule | PASS |
| 42 | CLI policy-check fails on a missing/invalid file | PASS |
| 43 | CLI calibrate reproduces results/calibration.json from the labelled CSV | PASS |
| 44 | in-flight request finishes during shutdown (200 after SIGTERM) | PASS |
| 45 | SIGTERM -> graceful shutdown (lifespan completes, 'Routelligence stopped') | PASS |
| 46 | logs are JSON lines | PASS |
| 47 | per-tenant rate limit -> 429 with Retry-After | PASS |
| 48 | rate limit is per tenant (other tenant still 200) | PASS |
| 49 | invalid X-Routelligence-Tenant -> 400 | PASS |
| 50 | cheap model down -> fallback_strong answers | PASS |
| 51 | circuit opens after BREAKER_FAILURES; /health degraded (503) lists the missing model | PASS |
| 52 | third request skips the open circuit (no cheap call) | PASS |
| 53 | strong model down during escalation -> fallback_cheap keeps the cheap answer | PASS |
| 54 | VeraCache down -> strong call still succeeds directly, veracache_errors counted | PASS |
| 55 | upstream unreachable -> 502 OpenAI-style error | PASS |
| 56 | upstream unreachable -> /health 503, /live still 200 | PASS |
| 57 | bad config (ERROR_BUDGET=5) refuses to start (exit 2) | PASS |
| 58 | bad config (SCORER=magic) refuses to start (exit 2) | PASS |
| 59 | bad config (invalid POLICY_FILE) refuses to start (exit 2) | PASS |

## Caveats

- ARC multiple-choice only. Free-form tasks need their own calibration data (`python -m routelligence.cli calibrate my_log.csv ...`).
- The guarantee is statistical and assumes exchangeable traffic. The violation rate at ε = 5 % was 8 % of splits vs a nominal 5 %, because of the
  small calibration halves (250).
- One CPU VM, sequential requests. Laptop and GPU numbers will differ. Dollar figures are illustrative assumptions.
