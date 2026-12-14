#!/usr/bin/env bash
# Exp 14 launcher on mercury2. Usage: bash run_all.sh <queue: 8|9>
set -uo pipefail
B=/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026
PY=/lfs/mercury2/0/brando9/compel_exp06/venv/bin/python   # read-only reuse of an existing env; nothing installed
E11=/lfs/mercury2/0/brando9/beyond_scale_exp11/repo/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026
export HF_HOME=$B/hf_cache TMPDIR=$B/tmp PYTHONNOUSERSITE=1; unset PYTHONPATH
export CUDA_VISIBLE_DEVICES=$1
TOK=${TOK:-50000000}
if [ "$1" = 8 ]; then SEED=0; T2V="mix_p010 mix_p025 mix_p050 mix_p000"; else SEED=1; T2V="mix_p075 mix_p090 mix_p100"; fi
for p in 0.5 0.1 0.9 0.25 0.75 0.0 1.0; do
  $PY $B/train_eval.py --data $B/data --out $B/outputs --p_pubmed $p --seed $SEED --tokens $TOK
done
for c in $T2V; do
  $PY $E11/run_exp_a2_baselines_modern.py --cache_dir $B/data/t2v_cache --out_dir $B/outputs/t2v --corpora $c --max_batches 20 --seeds 42 --skip_baselines
done
echo "QUEUE_$1_DONE"
