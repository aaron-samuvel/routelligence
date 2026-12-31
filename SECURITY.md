# Security Policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them
privately to the maintainer, Aaron Samuvel (aaronsamuvel@zohomail.in),
with a description of the issue, steps to reproduce, and the impact you
observed. You will get an acknowledgement as soon as possible, and a fix
or mitigation plan once the report is confirmed.

## Scope notes

Routelligence is a routing proxy in front of OpenAI-compatible LLM APIs,
so prompts and completions pass through it. Treat its logs, metrics and
dashboard as sensitive, and do not expose it to untrusted traffic
without reviewing your policy and tenant settings first.

The admin endpoints (`/admin/recent`, `/admin/policy`,
`/admin/policy/reload`, `/admin/policy/test`) are guarded by
`X-Admin-Token`, or by localhost access when `ADMIN_TOKEN` is unset.
Set `ADMIN_TOKEN` before exposing the proxy beyond your own machine.
Never commit API keys or `.env` files; use environment variables.
