#!/usr/bin/env bash
# Usage: ./run_all.sh smoke | full       Refuses to start while another process uses the GPU.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/aliseydi/anaconda3/bin/python}
MODE=${1:-}
[[ $MODE == smoke || $MODE == full ]] || { echo "usage: $0 smoke|full"; exit 2; }

apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader) \
    || { echo "nvidia-smi failed"; exit 1; }
if [[ -n $apps && ${FORCE:-0} != 1 ]]; then
    echo "GPU is in use, not starting (FORCE=1 overrides):"; echo "$apps"; exit 1
fi

if [[ $MODE == smoke ]]; then export CMP722_OUT="$PWD/outputs_smoke"; FLAG=--smoke
else export CMP722_OUT="$PWD/outputs"; FLAG=; fi
export TORCH_HOME="$PWD/torch_home"
mkdir -p "$CMP722_OUT"
{
    date
    [[ -f $CMP722_OUT/simclr/backbone.pt ]] || "$PY" src/pretrain_simclr.py $FLAG
    "$PY" src/run_experiments.py tune $FLAG
    "$PY" src/run_experiments.py final $FLAG
    "$PY" src/analyze.py
    date
} 2>&1 | tee -a "$CMP722_OUT/log.txt"
