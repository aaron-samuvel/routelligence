# Linux convenience targets (Windows: scripts\setup.ps1 / scripts\run.ps1 and the python commands in README)
PY := .venv/bin/python
.PHONY: setup run test lint data collect evaluate bench site
setup:    ; bash scripts/setup.sh --dev
run:      ; bash scripts/run.sh
test:     ; $(PY) -m pytest -q
lint:     ; .venv/bin/ruff check routelligence scripts tests && .venv/bin/ruff format --check routelligence scripts tests
data:     ; $(PY) scripts/prepare_data.py
collect:  ; $(PY) scripts/collect.py            # resumable; ~25 min on an 8-core CPU for 500 questions
evaluate: ; $(PY) scripts/evaluate.py
bench:    ; $(PY) scripts/bench_proxy.py        # needs the proxy running (make run)
site:     ; $(PY) scripts/build_site_data.py
