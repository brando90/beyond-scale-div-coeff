#!/usr/bin/env bash
set -euo pipefail

BASE="/lfs/mercury2/0/brando9/beyond_scale_exp11"
REPO="$BASE/repo"
EXP_DIR="$REPO/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"
UV="/lfs/mercury2/0/brando9/.local/bin/uv"

export HF_HOME="$BASE/hf_cache"
export HF_DATASETS_CACHE="$BASE/hf_cache/datasets"
export TMPDIR="$BASE/tmp"
export UV_CACHE_DIR="$BASE/uv_cache"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$UV_CACHE_DIR" "$BASE/smoke_cache" "$BASE/smoke_out"

echo "=== STEP 1: VENV SETUP ==="
if [ ! -x "$BASE/.venv/bin/python" ]; then
  "$UV" venv --python 3.11 "$BASE/.venv"
fi
"$UV" pip install --python "$BASE/.venv/bin/python" --index-url https://download.pytorch.org/whl/cu126 "torch==2.6.*"
"$UV" pip install --python "$BASE/.venv/bin/python" \
  transformers "datasets<4.0" sentence-transformers scikit-learn scipy pytest pandas hf_transfer pyarrow zstandard

PY="$BASE/.venv/bin/python"
"$PY" -c "import torch, transformers, datasets, sentence_transformers, sklearn, scipy; print('VENV_READY torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'devs=', torch.cuda.device_count()); assert torch.cuda.is_available(), 'CUDA MUST BE TRUE'"

echo "=== STEP 2: UNIT TESTS ==="
"$PY" -m pytest -q "$REPO/tests/test_div_coeff_disjoint_and_ci.py"

echo "=== STEP 3: SMOKE CACHE ALL 10 REAL CORPORA + MIX + LB/UB (N=5 x 64) ==="
CUDA_VISIBLE_DEVICES=0 "$PY" "$EXP_DIR/smoke_and_cache_batches.py" \
  --out_dir "$BASE/smoke_cache" \
  --num_batches 5 \
  --batch_size 64 \
  --buffer_size 10000

echo "=== STEP 4: SMOKE RUN TASK2VEC + BASELINES (LB, USPTO, PUBMED, C4, FINEWEB, UB) ==="
CUDA_VISIBLE_DEVICES=0 "$PY" "$EXP_DIR/run_exp_a2_baselines_modern.py" \
  --cache_dir "$BASE/smoke_cache" \
  --out_dir "$BASE/smoke_out" \
  --corpora lb uspto pubmed c4 fineweb ub \
  --max_batches 5

echo "=== STEP 5: SMOKE PROBE CHECK (pythia-160m & Qwen2.5-0.5B bf16) ==="
CUDA_VISIBLE_DEVICES=0 "$PY" "$EXP_DIR/run_exp_a5_probes.py" \
  --cache_dir "$BASE/smoke_cache" \
  --out_dir "$BASE/smoke_out" \
  --corpora lb pubmed c4 \
  --max_batches 4 \
  --probes EleutherAI/pythia-160m Qwen/Qwen2.5-0.5B

echo "=== SMOKE SUITE COMPLETE ==="
"$PY" - <<'PYEOF'
import json
from pathlib import Path
smoke_out = Path("/lfs/mercury2/0/brando9/beyond_scale_exp11/smoke_out")
print("\n--- SMOKE SUMMARY (Task2Vec GPT-2, N=5 x 64) ---")
for c in ["lb", "uspto", "pubmed", "c4", "fineweb", "ub"]:
    d = json.loads((smoke_out / f"{c}_seed42.json").read_text())
    t = d["task2vec"]
    print(f"  {c:10s}: mean={t['mean']:.4f}  jack95=[{t['ci_jack_low']:.4f}, {t['ci_jack_high']:.4f}]  vram={d['vram_mb']['task2vec_peak']:.0f}MB")
print("\n--- PROBE SMOKE ---")
s = json.loads((smoke_out / "a5_summary.json").read_text())
for pr, pdata in s["probes"].items():
    vals = {c: round(v["mean"], 4) for c, v in pdata.items()}
    print(f"  {pr:22s}: {vals}")
PYEOF
