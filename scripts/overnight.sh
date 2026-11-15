#!/usr/bin/env bash
# Full pipeline: equal-allowance tuning -> select -> main experiment (Part 2) -> Part 3 sweeps.
#   JOBS=22 PYTHON=.venv/bin/python bash scripts/overnight.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
echo "== tune $(date)"
$PY -m scripts.jobs tune | bash scripts/run_jobs.sh results/tune
echo "== select $(date)"
$PY -m scripts.jobs select results/tune > a4/tuned_hp.json
cat a4/tuned_hp.json
if [ -d results/main ] && [ ! -d results/main_v1 ]; then mv results/main results/main_v1; fi
echo "== main $(date)"
$PY -m scripts.jobs main | bash scripts/run_jobs.sh results/main
echo "== part3 $(date)"
$PY -m scripts.jobs part3 | bash scripts/run_jobs.sh results/part3
echo "== all done $(date)"
