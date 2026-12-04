# Changelog

All notable changes to Routelligence. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [SemVer](https://semver.org/).

## [0.1.0] - 2026-12-04

### Added
- OpenAI-compatible cascade router (`model: "auto"`): cheap model first, escalate when confidence < τ(ε).
  Scorers: `logprob` (option-letter / geometric-mean token probability), `consistency`, `verifier`.
- Regret-based error-budget calibration (Clopper-Pearson upper bound, fixed-sequence scan) and per-request `X-Routelligence-Error-Budget`.
- YAML routing policy with validation, hot reload (`POST /admin/policy/reload`) and dry-run (`POST /admin/policy/test`).
- Per-request cost and latency budgets (`X-Routelligence-Max-Cost-Usd`, `-Max-Latency-Ms` → `budget_capped`).
- Model-down fallback (`fallback_strong`, `fallback_cheap`) with a per-model circuit breaker.
- Optional VeraCache integration for strong-model calls (`VERACACHE_URL`), with direct fallback.
- SSE streaming (replay of the routed answer), API keys per tenant, per-tenant rate limits, body limit.
- `/live`, `/ready`, `/health`, `/metrics`, `/metrics/prometheus`, `/dashboard`, `/admin/recent`. JSON logs, graceful shutdown, strict config validation.
- CLI (`python -m routelligence.cli`): stats, health, ask, policy, policy-check, reload-policy, calibrate.
- Evaluation on 500 ARC questions with real CPU runs, combined-scorer study, live held-out benchmark, live feature check,
  `docs/research.md`, `docs/architecture.md`, GitHub Pages site, Docker image with CI smoke test.

[0.1.0]: https://github.com/aaron-samuvel/routelligence/releases/tag/v0.1.0
