#!/usr/bin/env bash
# Usage: launch.sh <stage dir> <gpu> <max MiB already used> <t2v nshards> "<t2v shards>" <train nshards> "<train shards>"
# Runs the listed worker shards on one GPU, then kills leftovers and records nvidia-smi.
set -euo pipefail
S=$1 G=$2 MAXUSED=$3 TN=$4 TS=$5 RN=$6 RS=$7
PY=${PYTHON:?set PYTHON}
export HF_HOME=$S/hf_cache TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=$G
pids=()
cleanup() {
    for pid in "${pids[@]:-}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > "$S/logs/nvidia_smi_exit.csv"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
used=$(nvidia-smi -i "$G" --query-gpu=memory.used --format=csv,noheader,nounits)
((used < MAXUSED)) || { echo "gpu $G busy ($used MiB)"; exit 2; }
for i in $TS; do
    "$PY" -u "$S/code/gpu_jobs.py" t2v --data "$S/data" --out "$S/out" --src "$S/code" \
        --shard "$i" --nshards "$TN" > "$S/logs/t2v_$i.log" 2>&1 &
    pids+=("$!")
done
for i in $RS; do
    "$PY" -u "$S/code/gpu_jobs.py" train --data "$S/data" --out "$S/out" --c4 "$S/data/c4_val.bin" \
        --shard "$i" --nshards "$RN" > "$S/logs/train_$i.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
pids=()
echo "ALL_DONE rc=$rc"
exit "$rc"
