#!/usr/bin/env bash
# Run job lines from stdin ("<log name> <a4.run arguments>") in parallel, one core each.
#   python -m scripts.jobs main | JOBS=20 PYTHON=.venv/bin/python bash scripts/run_jobs.sh results/main
# Finished runs (with run.json) are skipped: after a code change, move the old results/ folders away first.
set -uo pipefail
cd "$(dirname "$0")/.."
export OUT=$1 PY=${PYTHON:-python}
JOBS=${JOBS:-$(nproc)}
mkdir -p "$OUT/logs"
run_one() {
  name=$1; shift
  if [ -f "$OUT/$name/run.json" ]; then echo "skip $name"; return; fi   # resumable
  "$PY" -m a4.run "$@" --out "$OUT" > "$OUT/logs/$name.log" 2>&1 && echo "done $name" || echo "FAILED $name"
}
export -f run_one
xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
