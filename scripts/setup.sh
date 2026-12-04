#!/usr/bin/env bash
# One-command Linux setup:  bash scripts/setup.sh [--dev]
#  - creates .venv, installs pinned requirements, copies .env.example -> .env
#  - starts Ollama if needed and pulls CHEAP_MODEL and STRONG_MODEL
set -euo pipefail
cd "$(dirname "$0")/.."
DEV=0; for a in "$@"; do [ "$a" = --dev ] && DEV=1; done
PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 12), "Python 3.12+ required"'
[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
python -m pip install -q --upgrade pip
if [ "$DEV" = 1 ]; then pip install -q -r requirements-dev.txt; else pip install -q -r requirements-eval.txt; fi
[ -f .env ] || cp .env.example .env
set -a; . ./.env; set +a
if command -v ollama >/dev/null; then
  curl -fs "${UPSTREAM_BASE_URL%/v1}/api/version" >/dev/null || \
    { echo "starting ollama serve (127.0.0.1:11434)"; OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve >/tmp/ollama.log 2>&1 & sleep 3; }
  for m in "${CHEAP_MODEL:-qwen2.5:0.5b}" "${STRONG_MODEL:-llama3.2:3b}"; do
    ollama pull "$m" || bash scripts/ollama_manual_pull.sh "${m%%:*}" "${m#*:}"
  done
else
  echo "!! Ollama not found. Install it with:  curl -fsSL https://ollama.com/install.sh | sh"
fi
echo "Setup done.  Start the proxy with:  bash scripts/run.sh"
