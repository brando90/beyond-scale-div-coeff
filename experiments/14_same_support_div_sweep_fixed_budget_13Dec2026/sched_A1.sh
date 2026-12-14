#!/usr/bin/env bash
# Exp 14 amendment A1 polite scheduler (mercury2): jobs only on fully free GPUs (<1000 MiB used); never shares a GPU.
set -uo pipefail
B=/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026
PY=/lfs/mercury2/0/brando9/compel_exp06/venv/bin/python
E11=/lfs/mercury2/0/brando9/beyond_scale_exp11/repo/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026
export HF_HOME=$B/hf_cache TMPDIR=$B/tmp PYTHONNOUSERSITE=1; unset PYTHONPATH
S=$B/data/subsets; O=$B/outputs_A1; mkdir -p $O/t2v
until grep -q SUBSETS_READY $B/logs/prep_subsets.log 2>/dev/null; do sleep 60; done
JOBS=()
for s in 0 1; do for d in 0 1; do for k in high low; do JOBS+=("sub $k$d $s"); done; done
  [ $s = 0 ] && for a in high0 low0 high1 low1; do JOBS+=("t2v $a"); done; done
for s in 0 1; do for p in 0.5 0.0 1.0 0.25 0.75; do JOBS+=("sweep $p $s"); done; done
for p in 050 000 100 025 075; do JOBS+=("t2v sweep_p$p"); done
free_gpu() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1}' | while read g; do
  [ -e $B/tmp/claim_gpu$g ] && [ $(( $(date +%s) - $(stat -c %Y $B/tmp/claim_gpu$g) )) -lt 180 ] && continue; echo $g; break; done; }
for j in "${JOBS[@]}"; do
  set -- $j
  case $1 in
    sub) [ -e $O/$2_s$3.json ] && continue ;;
    sweep) [ -e $O/p$(python3 -c "print('%03d'%round($2*100))")_s$3.json ] && continue ;;
    t2v) [ -e $O/t2v/$2_seed42.json ] && continue ;;
  esac
  while :; do g=$(free_gpu); [ -n "$g" ] && break; sleep 120; done
  touch $B/tmp/claim_gpu$g
  case $1 in
    sub) CUDA_VISIBLE_DEVICES=$g nohup $PY $B/train_eval.py --data $B/data --out $O --p_pubmed 0.5 --seed $3 --tag $2 --uspto_bin $S/$2_uspto.bin --pubmed_bin $S/$2_pubmed.bin > $B/logs/A1_$2_s$3.log 2>&1 < /dev/null & ;;
    sweep) CUDA_VISIBLE_DEVICES=$g nohup $PY $B/train_eval.py --data $B/data --out $O --p_pubmed $2 --seed $3 > $B/logs/A1_sweep_p$2_s$3.log 2>&1 < /dev/null & ;;
    t2v) CUDA_VISIBLE_DEVICES=$g nohup $PY $E11/run_exp_a2_baselines_modern.py --cache_dir $B/data/t2v_cache_A1 --out_dir $O/t2v --corpora $2 --max_batches 20 --seeds 42 --skip_baselines > $B/logs/A1_t2v_$2.log 2>&1 < /dev/null & ;;
  esac
  echo "$(date '+%F %T %Z') launched [$j] on GPU $g pid $!" | tee -a $B/logs/sched_A1_launches.log
  sleep 150
done
wait; echo "SCHED_A1_ALL_DONE $(date)" >> $B/logs/sched_A1_launches.log
