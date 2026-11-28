#!/usr/bin/env bash
set -euo pipefail

BASE="/lfs/mercury2/0/brando9/beyond_scale_exp11"
REPO="$BASE/repo"
EXP_DIR="$REPO/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"
PY="$BASE/.venv/bin/python"

export HF_HOME="$BASE/hf_cache"
export HF_DATASETS_CACHE="$BASE/hf_cache/datasets"
export TMPDIR="$BASE/tmp"
unset PYTHONPATH
export PYTHONNOUSERSITE=1

mkdir -p "$BASE/cached_batches" "$BASE/outputs/a2" "$BASE/outputs/a3" "$BASE/outputs/a4" "$BASE/outputs/a5" "$BASE/outputs/a6" "$BASE/logs"

echo "=== STEP 1: CACHE DISJOINT BATCHES (N=20 x 512) ==="
"$PY" "$EXP_DIR/smoke_and_cache_batches.py" \
  --out_dir "$BASE/cached_batches" \
  --num_batches 20 \
  --batch_size 512 \
  --buffer_size 100000 \
  > "$BASE/logs/cache_full.log" 2>&1
echo "CACHE_READY"

echo "=== STEP 2: VERIFY ALL 10 GPUs IDLE BEFORE LAUNCH ==="
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

echo "=== STEP 3: LAUNCH 10 PARALLEL WORKERS ACROSS GPUs 0-9 ==="
CUDA_VISIBLE_DEVICES=0 nohup "$PY" "$EXP_DIR/run_exp_a2_baselines_modern.py" \
  --cache_dir "$BASE/cached_batches" --out_dir "$BASE/outputs/a2" \
  --corpora uspto pubmed --max_batches 20 \
  > "$BASE/logs/gpu0_a2_p1.log" 2>&1 &

CUDA_VISIBLE_DEVICES=1 nohup "$PY" "$EXP_DIR/run_exp_a2_baselines_modern.py" \
  --cache_dir "$BASE/cached_batches" --out_dir "$BASE/outputs/a2" \
  --corpora uspto_pubmed_mix wikitext103 --max_batches 20 \
  > "$BASE/logs/gpu1_a2_p2.log" 2>&1 &

CUDA_VISIBLE_DEVICES=2 nohup "$PY" "$EXP_DIR/run_exp_a2_baselines_modern.py" \
  --cache_dir "$BASE/cached_batches" --out_dir "$BASE/outputs/a2" \
  --corpora openwebtext c4 --max_batches 20 \
  > "$BASE/logs/gpu2_a2_p3.log" 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup "$PY" "$EXP_DIR/run_exp_a2_baselines_modern.py" \
  --cache_dir "$BASE/cached_batches" --out_dir "$BASE/outputs/a2" \
  --corpora the_pile fineweb --max_batches 20 \
  > "$BASE/logs/gpu3_a2_p4.log" 2>&1 &

CUDA_VISIBLE_DEVICES=4 nohup "$PY" "$EXP_DIR/run_exp_a2_baselines_modern.py" \
  --cache_dir "$BASE/cached_batches" --out_dir "$BASE/outputs/a2" \
  --corpora fineweb_edu dolma --max_batches 20 \
  > "$BASE/logs/gpu4_a2_p5.log" 2>&1 &

CUDA_VISIBLE_DEVICES=5 nohup bash -c '
  set -e
  "'"$PY"'" "'"$EXP_DIR"'/run_exp_a2_baselines_modern.py" \
    --cache_dir "'"$BASE"'/cached_batches" --out_dir "'"$BASE"'/outputs/a2" \
    --corpora slimpajama --max_batches 20
  "'"$PY"'" "'"$EXP_DIR"'/run_exp_a2_baselines_modern.py" \
    --cache_dir "'"$BASE"'/cached_batches" --out_dir "'"$BASE"'/outputs/a2" \
    --corpora lb ub --max_batches 15
  "'"$PY"'" "'"$EXP_DIR"'/run_lb_diagnostic.py" --out_dir "'"$BASE"'/outputs/a2"
' > "$BASE/logs/gpu5_a2_p6.log" 2>&1 &

CUDA_VISIBLE_DEVICES=6 nohup "$PY" "$EXP_DIR/run_exp_a3_batching_control.py" \
  --cache_dir "$BASE/cached_batches" --out_dir "$BASE/outputs/a3" \
  --num_batches 20 --batch_size 512 \
  --conditions uniform_interleaved source_homogeneous --out_name a3_part1.json \
  > "$BASE/logs/gpu6_a3_p1.log" 2>&1 &

CUDA_VISIBLE_DEVICES=7 nohup bash -c '
  set -e
  "'"$PY"'" "'"$EXP_DIR"'/run_exp_a3_batching_control.py" \
    --cache_dir "'"$BASE"'/cached_batches" --out_dir "'"$BASE"'/outputs/a3" \
    --num_batches 20 --batch_size 512 \
    --conditions length_sorted semantic_clustered --out_name a3_part2.json
  "'"$PY"'" "'"$EXP_DIR"'/run_exp_a6_mmlu_slice_and_forensics.py" \
    --out_dir "'"$BASE"'/outputs/a6" --per_slice 250
' > "$BASE/logs/gpu7_a3_p2_a6.log" 2>&1 &

CUDA_VISIBLE_DEVICES=8 nohup "$PY" "$EXP_DIR/run_exp_a4_ginc_controls.py" \
  --out_dir "$BASE/outputs/a4" --num_batches 15 --batch_size 128 \
  --sweeps variety duplication --out_name a4_part1.json \
  > "$BASE/logs/gpu8_a4_p1.log" 2>&1 &

CUDA_VISIBLE_DEVICES=9 nohup "$PY" "$EXP_DIR/run_exp_a4_ginc_controls.py" \
  --out_dir "$BASE/outputs/a4" --num_batches 15 --batch_size 128 \
  --sweeps disparity balance --out_name a4_part2.json \
  > "$BASE/logs/gpu9_a4_p2.log" 2>&1 &

echo "LAUNCHED 10 MERCURY2 WORKERS (detached nohup)."
