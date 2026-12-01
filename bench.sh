#!/usr/bin/env bash
# One command: run tests, benchmark baseline vs batching, draw charts.
#   ./bench.sh              -> mock model (fast, no downloads)
#   ./bench.sh distilbert   -> real DistilBERT on CPU (downloads ~270 MB once)
#   ./bench.sh all          -> both
set -euo pipefail
cd "$(dirname "$0")"

MODELS=("${1:-mock}")
[[ "${MODELS[0]}" == "all" ]] && MODELS=(mock distilbert)

python -m pytest -q
for m in "${MODELS[@]}"; do
  python -m bench.run_bench --model "$m" --duration "${DURATION:-10}"
  python -m bench.plot --model "$m"
done
echo "Results and charts are in bench/results/"
