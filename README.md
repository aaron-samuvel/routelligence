# Routelligence

**Confidence-aware, error-budget-calibrated cascade routing for OpenAI-compatible LLM APIs**

[![CI](https://github.com/aaron-samuvel/routelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/aaron-samuvel/routelligence/actions/workflows/ci.yml)
· Project site: https://aaron-samuvel.github.io/routelligence/ · [Changelog](CHANGELOG.md) · [Architecture](docs/architecture.md) · [Research notes](docs/research.md) · [Results](RESULTS.md)

Routelligence is a drop-in, OpenAI-compatible proxy (`POST /v1/chat/completions`, `model: "auto"`). It answers each request with a
**small model first** (default `qwen2.5:0.5b` on Ollama), reads that model's own token probabilities, and escalates to a **larger model**
(default `llama3.2:3b`) only when confidence is below a threshold. The threshold is not guessed. It is **calibrated** so that the accuracy lost
compared with always using the large model (the *regret*) stays under an error budget ε, using a 95 % Clopper-Pearson upper bound and fixed-sequence testing.

## Features

| Area | What you get |
|---|---|
| Cascade routing | cheap → strong with `logprob` (free), `consistency` (+N cheap calls) or `verifier` (+1 cheap call) scorers, under a calibrated τ(ε) |
| Error budget | `ERROR_BUDGET` default, per-request `X-Routelligence-Error-Budget`, per-rule budgets, `X-Routelligence-Threshold` / `-Force: cheap|strong` overrides |
| Routing policy | YAML rules (`POLICY_FILE`): keywords, regex, length, tenant, header and model matches → `cascade` / `cheap` / `strong`, per-rule ε, τ, models and scorer. Hot reload and dry-run test endpoint |
| Per-request budgets | `X-Routelligence-Max-Cost-Usd`, `X-Routelligence-Max-Latency-Ms`: an escalation that would exceed them keeps the cheap answer (`budget_capped`) |
| Model-down fallback | cheap down → strong answers (`fallback_strong`), strong down → cheap answer kept (`fallback_cheap`), per-model circuit breaker |
| VeraCache integration | `VERACACHE_URL`: strong-model calls go through [VeraCache](https://github.com/aaron-samuvel/veracache), so expensive answers are cached. If VeraCache fails, calls go direct. VeraCache can also sit **in front** of Routelligence |
| Streaming | `stream: true` returns OpenAI-style SSE. The routing decision is made first, then the final answer is streamed |
| Multi-tenancy, auth, limits | `API_KEYS=key:tenant`, per-tenant token-bucket rate limit (429 + `Retry-After`), body-size limit |
| Observability | JSON logs, `/metrics` (JSON), `/metrics/prometheus` (routes, tokens, fallbacks, circuits, latency histogram), `/dashboard`, admin `/admin/recent` |
| Operations | `/live`, `/ready`, `/health` probes, strict config validation (exit 2 on bad settings or policy), graceful shutdown, Dockerfile + compose, CI with a Docker smoke test |
| Tooling | CLI `python -m routelligence.cli` (stats, health, ask, policy, policy-check, reload-policy, calibrate from your own logs) |

## How it works

```mermaid
flowchart LR
  C[Client / OpenAI SDK] -->|model=auto| A[Routelligence<br/>auth · limits · policy]
  A -- "rule: strong" --> S
  A -- "rule: cheap" --> CH
  A -- cascade --> CH[Cheap model<br/>qwen2.5:0.5b + logprobs]
  CH --> K{"confidence ≥ τ(ε)?"}
  K -- yes --> R[Answer + X-Routelligence-* headers]
  K -- no --> B{cost / latency<br/>budget ok?}
  B -- no --> R
  B -- yes --> S[Strong model<br/>llama3.2:3b] --> R
  S -. optional .-> V[(VeraCache)]
  Cal[Calibrator<br/>Clopper-Pearson + fixed-sequence] -. "τ per ε" .-> K
```

Full design (request lifecycle, failure modes, security, scaling): [docs/architecture.md](docs/architecture.md).

## Quick start: Windows 11 laptop (8 GB RAM)

1. Install **Python 3.12+** (`winget install Python.Python.3.12`) and **Ollama for Windows** (https://ollama.com/download/windows).
2. ```powershell
   git clone https://github.com/aaron-samuvel/routelligence
   cd routelligence
   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1     # .venv, pinned packages, .env, pulls both models
   powershell -ExecutionPolicy Bypass -File scripts\run.ps1       # proxy on http://127.0.0.1:8100
   ```
The two models need about 2.4 GB of disk. With only 8 GB of RAM, `STRONG_MODEL=llama3.2:1b` also works (recalibrate first, see below).

## Quick start: Linux

```bash
curl -fsSL https://ollama.com/install.sh | sh
git clone https://github.com/aaron-samuvel/routelligence && cd routelligence
bash scripts/setup.sh && bash scripts/run.sh
# or: docker compose up -d   (uses Ollama on the host)
```

## Usage

```bash
curl -s http://127.0.0.1:8100/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Which gas do plants absorb? A) Oxygen B) Carbon dioxide C) Nitrogen D) Helium. Answer with the letter."}]}' \
  -D - | grep -i x-routelligence
```
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8100/v1", api_key="unused")
r = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "..."}],
                                   extra_headers={"X-Routelligence-Error-Budget": "0.05"})
print(r.model_extra["routelligence"])  # {'route': 'cheap', 'confidence': 0.93, 'threshold': 0.83, 'answered_by': 'qwen2.5:0.5b', ...}
```

| Request header | Effect |
|---|---|
| `X-Routelligence-Error-Budget: 0.05` | use the threshold calibrated for this budget |
| `X-Routelligence-Threshold: 0.9` | force a threshold |
| `X-Routelligence-Force: cheap` / `strong` | skip the cascade (beats the policy) |
| `X-Routelligence-Max-Cost-Usd: 0.0001` | do not escalate if that would exceed this estimated spend (assumed prices) |
| `X-Routelligence-Max-Latency-Ms: 1500` | do not escalate if the strong model's recent latency would exceed this |
| `Authorization: Bearer <key>` | required when `API_KEYS` is set. The key selects the tenant |
| `X-Routelligence-Tenant: team-a` | tenant name when `API_KEYS` is not set |

Response headers: `X-Routelligence-Route` (`cheap`, `escalated`, `policy_cheap`, `policy_strong`, `forced_*`, `budget_capped`, `fallback_cheap`, `fallback_strong`, `direct`),
`-Model`, `-Confidence`, `-Threshold`, `-Latency-Ms`, `-Tenant`, `-Policy-Rule` and `-VeraCache`. Any other `model` name is passed straight through (`direct`).

**Routing policy** (`POLICY_FILE=examples/policy.yaml`):

```yaml
version: 1
default:
  action: cascade            # calibrated cheap -> strong cascade
rules:
  - name: code-and-math-go-strong
    match:
      any_keywords: ["stack trace", "traceback", "write a function", "sql query", "prove that"]
    action: strong
  - name: tiny-greetings-stay-cheap
    match:
      regex: "^(hi|hello|hey|thanks|thank you)\\b"
      max_chars: 40
    action: cheap
  - name: premium-tenant-strict-budget
    match:
      headers: {x-tier: premium}
    action: cascade
    error_budget: 0.01
```
Validate it with `python -m routelligence.cli policy-check examples/policy.yaml --prompt "hello"`. Reload it without a restart with `POST /admin/policy/reload` (an invalid file is rejected and the old policy stays).

**CLI**

```bash
python -m routelligence.cli stats | health | policy
python -m routelligence.cli ask "question" --budget 0.05 --stream
python -m routelligence.cli calibrate my_log.csv --cheap qwen2.5:0.5b --strong llama3.2:3b --out results/calibration.json
#   CSV columns: confidence, cheap_correct, strong_correct (one row per labelled request)
```

**Endpoints**: `POST /v1/chat/completions`, `GET /v1/models`, `/live`, `/ready`, `/health`, `/metrics`, `/metrics/prometheus`, `/dashboard`,
admin (`X-Admin-Token`, or localhost when `ADMIN_TOKEN` is unset): `GET /admin/recent`, `GET /admin/policy`, `POST /admin/policy/reload`, `POST /admin/policy/test`.

**With VeraCache.** Either put VeraCache in front (in VeraCache's `.env`: `UPSTREAM_BASE_URL=http://127.0.0.1:8100/v1`, `LLM_MODEL=auto`), so hits skip routing entirely,
or set `VERACACHE_URL=http://127.0.0.1:8000/v1` here, so only strong-model answers are cached (cheap calls need fresh log-probs).

## Results

500 ARC-Easy/Challenge test questions, real runs on an 8-core CPU VM (no GPU). Prices are **assumed** (qwen2.5:0.5b $0.05, llama3.2:1b $0.10, llama3.2:3b $0.30 per 1M tokens) and are for illustration only. Details are in [RESULTS.md](RESULTS.md).

| Strategy | Accuracy | Escalated | Mean latency | Est. $ / 1k req |
|---|---|---|---|---|
| cheap only (qwen2.5:0.5b) | 57.6 % | 0 % | 261 ms | – |
| strong only (llama3.2:3b) | 70.4 % | 100 % | 2,701 ms | $0.0284 |
| **cascade, ε = 5 %** (test half, mean of 50 splits) | **69.7 %** | 69.7 % | 2,251 ms | $0.0254 |
| cascade, ε = 10 % | 68.2 % | 52.6 % | 1,735 ms | – |
| random routing at the same escalation rate (ε = 5 %) | 66.8 % | 69.7 % | – | – |
| oracle router (upper bound) | 80.6 % | 42.4 % | – | – |

Scorer AUROC (predicting when the cheap model is wrong): logprob 0.756, self-consistency 0.711, verifier 0.605. Combining scorers gave **no** gain (negative result, `results/combined_scorer.json`).
At ε = 1 % no threshold is provably safe, so the cascade always escalates (as it should).

**Live, on 120 fresh held-out questions** through the running proxy (ε = 2 %): cascade 71.7 % vs strong-only 66.7 % vs cheap-only 47.5 %, with 21.7 % answered by the 0.5b model alone.
With VeraCache in front, repeated requests took **14 ms p50** instead of 659 ms (total 85.7 s → 7.0 s).
**Live feature check: 59/59 PASS** (`scripts/live_feature_check.py`; the table is in [RESULTS.md](RESULTS.md#3-live-feature-check-5959-pass)).

## Reproducing

```bash
python scripts/prepare_data.py        # 500 ARC-Easy/Challenge test questions (seed 7)
python scripts/collect.py             # real answers + log-probs from 0.5b, 1b, 3b (~25 min CPU, resumable)
python scripts/evaluate.py            # strategies, 50-split calibration study, results/calibration.json
python scripts/eval_combined_scorer.py
python scripts/bench_proxy.py --fresh --out bench_live --chain-url http://127.0.0.1:8001   # live, held-out questions
python scripts/live_feature_check.py  # starts real instances, exercises every feature
python scripts/build_site_data.py
```

## Tests and CI

`pytest -q`: **65 passed, 2 skipped** without a live proxy (as in CI), and **67 passed** with the proxy on :8100 and `VERACACHE_CHAIN_URL=http://127.0.0.1:8001` (the 2 end-to-end tests). It runs the unit tests and proxy integration tests with a fake upstream: routing, scorers, calibration, policy, fallbacks and breaker,
budgets, VeraCache integration, auth, rate limits, streaming, Prometheus, probes, config validation and CLI. End-to-end tests run when a live proxy is up.
GitHub Actions runs ruff and pytest on Python 3.12 and 3.13, builds the Docker image and smoke-tests it.

## Limitations

- Calibrated and evaluated on multiple-choice ARC questions only (exact-letter grading). For free-form tasks, the `logprob` scorer uses the geometric-mean token probability,
  which was **not** evaluated here. Recalibrate on your own labelled traffic.
- The guarantee assumes live traffic resembles the calibration data, and 500 questions give wide bounds. At ε = 5 %, 8 % of splits exceeded the budget (nominal 5 %).
- Dollar figures use **assumed** prices. Latency was measured on one 8-core CPU VM, so laptop numbers will differ.
- Rate limits, breakers and metrics are per process.

## Licence

MIT
