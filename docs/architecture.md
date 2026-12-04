# Routelligence: architecture and system design

Routelligence is a stateless, OpenAI-compatible HTTP proxy. A request names `model: "auto"` (or `routelligence`).
The proxy answers it with a small model when the small model is confident enough, and otherwise with a larger model.
"Confident enough" is a threshold calibrated so that the accuracy given up by not escalating stays under an error budget ε.

## 1. Components

```mermaid
flowchart LR
  C[Client<br/>OpenAI SDK / curl / CLI] -->|POST /v1/chat/completions| A[FastAPI app<br/>auth · rate limit · validation]
  A --> P{YAML policy<br/>first matching rule}
  P -- strong --> S
  P -- cheap --> CH
  P -- cascade --> CH[Cheap model call<br/>qwen2.5:0.5b + logprobs]
  CH --> SC{"confidence ≥ τ(ε)?"}
  SC -- yes --> R[Response + X-Routelligence-* headers]
  SC -- no --> B{cost / latency<br/>budget allows?}
  B -- no --> R
  B -- yes --> S[Strong model call<br/>llama3.2:3b]
  S -. optional .-> V[(VeraCache<br/>caches strong answers)]
  S --> R
  K[Calibrator<br/>Clopper-Pearson + fixed-sequence] -. "τ per ε" .-> SC
  BR[Circuit breaker<br/>per model] -. skip / fallback .-> CH
  BR -. skip / fallback .-> S
  A --> M[Metrics · Prometheus · dashboard]
```

| Module | Responsibility |
|---|---|
| `routelligence/app.py` | HTTP API, auth (`API_KEYS`), per-tenant rate limit, body limit, header parsing, SSE replay, probes, metrics, dashboard, admin API, JSON logs, graceful shutdown |
| `routelligence/router.py` | `Router.route()`: policy action, cheap call, scoring, budget checks, escalation, fallbacks, VeraCache for strong calls |
| `routelligence/scorers.py` | Confidence signals: option-letter probability / geometric-mean token probability (`logprob`), self-consistency, P(Yes) verifier |
| `routelligence/calibration.py` | Regret loss, Clopper-Pearson / Wilson bounds, fixed-sequence threshold scan, `CalibrationTable` (JSON) |
| `routelligence/policy.py` | YAML policy parsing, validation and first-match decisions. Hot reload via the admin API |
| `routelligence/breaker.py` | Per-model consecutive-failure circuit breaker and latency EWMA (used by the latency budget) |
| `routelligence/metrics.py` | Counters, latency percentiles and histogram, recent-request ring buffer (admin only), Prometheus text format |
| `routelligence/llm.py` | Async/sync OpenAI-compatible clients that parse token log-probs (and the `X-VeraCache` status) |
| `routelligence/cli.py` | `stats`, `health`, `ask`, `policy`, `policy-check`, `reload-policy`, `calibrate` |
| `routelligence/static/dashboard.html` | Static dashboard with no build step. Polls `/metrics`, `/health` and the admin API |

## 2. Request lifecycle

```mermaid
sequenceDiagram
  participant C as Client
  participant R as Routelligence
  participant P as Policy
  participant Ch as Cheap model
  participant VC as VeraCache (optional)
  participant St as Strong model
  C->>R: POST /v1/chat/completions (model=auto, headers)
  R->>R: body limit · auth → tenant · token bucket · JSON/headers validation
  R->>P: decide(last user message, tenant, headers, model)
  P-->>R: rule (action, ε / τ / model overrides)
  alt action = strong (or X-Routelligence-Force: strong)
    R->>VC: strong call (if VERACACHE_URL)
    VC-->>R: HIT (no tokens spent) or MISS → St
  else cascade
    R->>Ch: chat (logprobs=true, top_logprobs=5)
    Ch-->>R: answer + token log-probs
    R->>R: confidence = P(chosen option) or geo-mean token prob
    alt confidence ≥ τ(ε)
      R-->>C: cheap answer (route=cheap)
    else budget headers would be exceeded
      R-->>C: cheap answer (route=budget_capped)
    else
      R->>VC: strong call (or directly to St)
      VC-->>R: answer
      R-->>C: strong answer (route=escalated)
    end
  end
  Note over R,St: cheap down → strong answers (fallback_strong)<br/>strong down → cheap answer kept (fallback_cheap)<br/>both down → 502
```

Every response carries `X-Routelligence-Route`, `-Model`, `-Confidence`, `-Threshold`, `-Latency-Ms`, `-Tenant`, `-Policy-Rule`
and `-VeraCache` headers. The same information is in the body under `routelligence`. For streams, it is in the final chunk.

## 3. Calibration (offline → JSON → online)

1. `scripts/collect.py` records real answers and token log-probs from each model on labelled questions (`data/records.jsonl`).
   In production, log `confidence, cheap_correct, strong_correct` and use `python -m routelligence.cli calibrate log.csv`.
2. Loss per request when kept on the cheap model: `regret = cheap wrong ∧ strong right`.
3. Scan τ from 1.00 down to 0.00 in steps of 0.01. At each τ, compute the 95 % Clopper-Pearson upper bound of the mean regret of the
   requests that would be kept. Stop at the first τ whose bound exceeds ε. The last passing τ is the answer. If none passes, τ = ∞ (always escalate),
   which is reported as infeasible.
4. `results/calibration.json` stores τ for each ε, tagged with the cheap model, strong model and scorer. The proxy ignores a file whose tags do not match its config
   and falls back to `DEFAULT_THRESHOLD`, logging a warning.
5. Per request, `X-Routelligence-Error-Budget` picks the calibrated τ for that ε (or the nearest stricter calibrated budget).
   A policy rule can also set ε or τ.

Guarantee (and its limits): under exchangeability between calibration and live traffic, with probability ≥ 95 % over the calibration draw,
the expected regret of the chosen τ is ≤ ε. Distribution shift (new task types, a new model version) breaks the assumption. Recalibrate when models or traffic change.

## 4. Failure modes and how they are handled

| Failure | Behaviour |
|---|---|
| Invalid config (`ERROR_BUDGET=5`, bad URL, short API key, invalid policy) | Process exits with code 2 and a readable message before binding the port |
| Cheap model down (connection error, timeout, 5xx, 404 model not found) | Strong model answers (`fallback_strong`). After `BREAKER_FAILURES` consecutive failures, the cheap model is skipped for `BREAKER_COOLDOWN_S` |
| Strong model down during escalation or forced strong | The cheap answer is returned, labelled `fallback_cheap` with a note |
| Both models down | `502 upstream_error`. `/health` reports `degraded` (503) |
| Upstream 4xx (bad request parameters) | Passed through as that 4xx. Not counted as "model down" |
| Scorer call fails (verifier/consistency) | Treated as low confidence, so the request escalates |
| VeraCache down or erroring | Strong call goes directly upstream. Counted in `veracache_errors`. The request still succeeds |
| Bad policy on hot reload | Rejected with 400, and the previous policy stays active |
| Oversized body / bad JSON / bad headers | 413 / 400 with an OpenAI-style error body |
| Abuse | 401 without a valid key (when `API_KEYS` is set), 429 + `Retry-After` per tenant |
| SIGTERM | `/ready` turns 503, in-flight requests drain (`timeout_graceful_shutdown=20` s), clients close, and "Routelligence stopped" is logged |

## 5. Security

- Bind to `127.0.0.1` by default. With `API_KEYS`, every chat request needs `Authorization: Bearer <key>`, and the key selects the tenant.
- Admin endpoints (`/admin/*`) need `X-Admin-Token` when `ADMIN_TOKEN` is set. Otherwise they accept localhost only.
- Public `/metrics` contains no prompt text. Recent prompts are only in admin `/admin/recent`.
- No secrets in the repository. `.env` is git-ignored.

## 6. Scaling and deployment

- The proxy is stateless apart from in-process metrics, rate-limit buckets and breaker state. Run several replicas behind a load balancer.
  Limits and breakers are then per replica.
- The cost is dominated by model inference. The proxy adds a few milliseconds per request, and the `logprob` scorer needs no extra model call.
- Docker: `docker compose up -d` (Ollama on the host). The image runs as a non-root user, has a healthcheck on `/ready`, and starts with `STOPSIGNAL SIGTERM`.
- CI builds the image and smoke-tests probes, policy loading, upstream-down handling, graceful stop and config validation.

## 7. Configuration reference

See [`.env.example`](../.env.example). The most important settings are `UPSTREAM_BASE_URL`, `CHEAP_MODEL`, `STRONG_MODEL`, `SCORER`, `CALIBRATION_FILE`,
`ERROR_BUDGET`, `POLICY_FILE`, `FALLBACK`, `BREAKER_*`, `VERACACHE_URL`, `API_KEYS`, `ADMIN_TOKEN`, `RATE_LIMIT_*` and `PRICE_*` (assumed prices).
