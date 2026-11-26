#!/bin/bash
# Recovery benchmark on main's narrower dent (sigma 3 mm, 2026-11-18): baselines, LLM decider/planner, LLM G-code on trays
cd "$(dirname "$0")/.."                       # repo root; logs go to data/logs
PY=${PY:-python}
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
run() {
  for try in 1 2 3 4 5 6; do
    systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0       "$PY" -m simulation.dent_bench --n 150 --out results/dent_bench_v2 "$@"
    st=$?; echo "try $try status=$st: $*"; [ $st -eq 0 ] && return 0
  done; return 1
}
run --measure truth --policies ignore scrap agent
run --measure fit --policies scrap agent llm llm_plan
run --measure fit --policies llm_gcode --ids 0 3 6 9 12 15 18 21 24 27 30 33 36 39 42 45 48 51 54 57 60 63 66 69 72 75 78 81 84 87 90 93 96 99 102 105 108 111 114 117 120 123 126 129 132 135 138 141 144 147
echo "exit=$?"
