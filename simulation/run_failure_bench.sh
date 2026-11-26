#!/bin/bash
# 100 failures (detection and recovery rates), and program-aided vs layer-by-layer LLM G-code on the same 50 tray cases
cd "$(dirname "$0")/.."                       # repo root; logs go to data/logs
PY=${PY:-python}
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
retry() {
  for try in 1 2 3 4 5 6; do
    systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 "$PY" -m "$@"
    st=$?; echo "try $try status=$st: $*"; [ $st -eq 0 ] && return 0
  done; return 1
}
retry simulation.failure_bench --failures 100 --policies agent llm_prog cascade_prog --out results/failure_bench
TRAYS=$(seq 0 3 147)
retry simulation.dent_bench --n 150 --measure fit --policies llm_prog --ids $TRAYS --out results/dent_bench_v2 --cache-measure
echo "exit=$?"
