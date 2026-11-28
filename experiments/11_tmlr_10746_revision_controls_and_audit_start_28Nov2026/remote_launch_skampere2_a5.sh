#!/usr/bin/env bash
set -euo pipefail

BASE="/lfs/skampere2/0/brando9/beyond_scale_exp11"
REPO="$BASE/repo"
EXP_DIR="$REPO/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"
UV=$(command -v uv || echo "/lfs/skampere2/0/brando9/.local/bin/uv")

export HF_HOME="$BASE/hf_cache"
export HF_DATASETS_CACHE="$BASE/hf_cache/datasets"
export TMPDIR="$BASE/tmp"
export UV_CACHE_DIR="$BASE/uv_cache"
unset PYTHONPATH
export PYTHONNOUSERSITE=1

mkdir -p "$BASE/cached_batches" "$BASE/outputs/a2" "$BASE/outputs/a5" "$BASE/logs" "$TMPDIR" "$HF_HOME" "$UV_CACHE_DIR"

if [ ! -x "$BASE/.venv/bin/python" ]; then
  "$UV" venv --python 3.11 "$BASE/.venv"
  "$UV" pip install --python "$BASE/.venv/bin/python" --index-url https://download.pytorch.org/whl/cu126 "torch==2.6.*"
  "$UV" pip install --python "$BASE/.venv/bin/python" \
    transformers "datasets<4.0" sentence-transformers scikit-learn scipy pytest pandas hf_transfer pyarrow zstandard
fi
PY="$BASE/.venv/bin/python"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA MUST BE TRUE'; print('SKAMPERE2_VENV_READY', torch.__version__, torch.cuda.device_count())"

echo "=== VERIFY GPUs 6 & 7 IDLE BEFORE LAUNCH ==="
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

# Copy exact cached batches from mercury2 (generated with N=20 x 512)
rsync -az mercury2:/lfs/mercury2/0/brando9/beyond_scale_exp11/cached_batches/ "$BASE/cached_batches/"

CUDA_VISIBLE_DEVICES=6 nohup bash -c '
  set -e
  "'"$PY"'" "'"$EXP_DIR"'/run_exp_a5_probes.py" \
    --cache_dir "'"$BASE"'/cached_batches" --out_dir "'"$BASE"'/outputs/a5" \
    --corpora lb ub uspto pubmed uspto_pubmed_mix wikitext103 openwebtext c4 fineweb fineweb_edu \
    --max_batches 15 --probes EleutherAI/pythia-160m --summary_name a5_pythia_summary.json
  "'"$PY"'" "'"$EXP_DIR"'/run_exp_a2_baselines_modern.py" \
    --cache_dir "'"$BASE"'/cached_batches" --out_dir "'"$BASE"'/outputs/a2" \
    --corpora pubmed c4 fineweb_edu --max_batches 15 --seeds 43 44 --skip_baselines
' > "$BASE/logs/gpu6_sk2_a5_pythia_and_seeds.log" 2>&1 &

CUDA_VISIBLE_DEVICES=7 nohup "$PY" "$EXP_DIR/run_exp_a5_probes.py" \
  --cache_dir "$BASE/cached_batches" --out_dir "$BASE/outputs/a5" \
  --corpora uspto pubmed uspto_pubmed_mix wikitext103 openwebtext c4 fineweb fineweb_edu \
  --max_batches 15 --probes Qwen/Qwen2.5-0.5B --summary_name a5_qwen_summary.json \
  > "$BASE/logs/gpu7_sk2_a5_qwen.log" 2>&1 &

echo "LAUNCHED 2 SKAMPERE2 H200 WORKERS (GPUs 6 & 7)."
