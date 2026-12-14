#!/usr/bin/env bash
# Exp 14 polite GPU scheduler (mercury2): run each job only on a GPU that is fully free (<1000 MiB used, no procs).
# Never shares a GPU with another job. Idempotent: train_eval.py skips finished runs; t2v skipped if output exists.
set -uo pipefail
B=/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026
PY=/lfs/mercury2/0/brando9/compel_exp06/venv/bin/python
E11=/lfs/mercury2/0/brando9/beyond_scale_exp11/repo/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026
export HF_HOME=$B/hf_cache TMPDIR=$B/tmp PYTHONNOUSERSITE=1; unset PYTHONPATH
TOK=${TOK:-50000000}
until grep -q DATA_READY $B/logs/prep.log; do sleep 60; done
JOBS=()
for p in 0.5 0.1 0.9 0.25 0.75 0.0 1.0; do JOBS+=("train $p 0"); done
for c in mix_p010 mix_p025 mix_p050 mix_p075 mix_p090; do JOBS+=("t2v $c"); done
for p in 0.5 0.1 0.9 0.25 0.75 0.0 1.0; do JOBS+=("train $p 1"); done
for c in mix_p000 mix_p100; do JOBS+=("t2v $c"); done
free_gpu() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1}' | while read g; do
  [ -e $B/tmp/claim_gpu$g ] && [ $(( $(date +%s) - $(stat -c %Y $B/tmp/claim_gpu$g) )) -lt 180 ] && continue; echo $g; break; done; }
for j in "${JOBS[@]}"; do
  set -- $j
  if [ $1 = t2v ] && ls $B/outputs/t2v/$2_seed42.json >/dev/null 2>&1; then continue; fi
  if [ $1 = train ] && [ -e $B/outputs/p$(printf %03d $(python3 -c "print(round($2*100))"))_s$3.json ]; then continue; fi
  while :; do g=$(free_gpu); [ -n "$g" ] && break; sleep 120; done
  touch $B/tmp/claim_gpu$g
  if [ $1 = train ]; then
    CUDA_VISIBLE_DEVICES=$g nohup $PY $B/train_eval.py --data $B/data --out $B/outputs --p_pubmed $2 --seed $3 --tokens $TOK > $B/logs/train_p$2_s$3.log 2>&1 < /dev/null &
  else
    CUDA_VISIBLE_DEVICES=$g nohup $PY $E11/run_exp_a2_baselines_modern.py --cache_dir $B/data/t2v_cache --out_dir $B/outputs/t2v --corpora $2 --max_batches 20 --seeds 42 --skip_baselines > $B/logs/t2v_$2.log 2>&1 < /dev/null &
  fi
  echo "$(date '+%F %T %Z') launched [$j] on GPU $g pid $!" | tee -a $B/logs/sched_launches.log
  sleep 150
done
wait; echo "SCHED_ALL_DONE $(date)" >> $B/logs/sched_launches.log
