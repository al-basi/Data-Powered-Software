#!/usr/bin/env bash
# Main experiment (Part 2) only, with the tuned config in a4/tuned_hp.json:
# 2 algorithms x 3 trained settings x 5 seeds = 30 runs, B agents also evaluated on D.
# The full pipeline (tuning -> main -> Part 3) is scripts/overnight.sh.
#   JOBS=20 PYTHON=.venv/bin/python bash scripts/run_main.sh
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON:-python}" -m scripts.jobs main | bash scripts/run_jobs.sh "${OUT:-results/main}"
