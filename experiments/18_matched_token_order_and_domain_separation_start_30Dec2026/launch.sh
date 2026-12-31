#!/usr/bin/env bash
# Run from the root of the staged code. Supply cache parent, output directory and empty GPU indices.
set -euo pipefail
: "${PYTHON:?set PYTHON}"
export HF_HOME="$1/hf_cache" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$2
shift 2
mkdir -p "$out"
gpus=("$@")
count=$#
((count > 0))
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for gpu in "${gpus[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ ]]
    used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
    ((used < 10)) || exit 2
done
for ((i=0; i<count; i++)); do
    export CUDA_VISIBLE_DEVICES="${gpus[i]}"
    indices=()
    for ((j=i; j<40; j+=count)); do indices+=("$j"); done
    "$PYTHON" -u experiments/18_matched*/collect.py --cache "$HF_HOME/../cached_batches" \
        --out "$out" "${indices[@]}" >"$out/worker-$i.log" 2>&1 &
    pids+=("$!")
    echo "shard=$i pid=$! gpu=$CUDA_VISIBLE_DEVICES batches=${indices[*]}"
done
rc=0
for i in "${!pids[@]}"; do
    wait "${pids[i]}" || rc=1
    unset 'pids[i]'
done
exit "$rc"
