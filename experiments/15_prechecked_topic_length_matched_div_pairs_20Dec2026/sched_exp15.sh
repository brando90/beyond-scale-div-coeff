#!/usr/bin/env bash
# Exp 15 scheduler (SNAP mercury2): Task2Vec screening -> confirmation -> pre-training gate -> (only if >= 4 pairs pass) training.
# Uses only FULLY free GPUs (<1000 MiB used); never shares a GPU; never touches other users' or other bots' jobs.
# Training additionally waits for the file TRAIN_OK, created only after the gate results are committed to main.
set -uo pipefail
B=/dfs/scratch0/brando9/bsdc_exp15_20Dec2026
PY=/lfs/mercury2/0/brando9/compel_exp06/venv/bin/python
E11=/lfs/mercury2/0/brando9/beyond_scale_exp11/repo/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026
DATA=/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026/data
export HF_HOME=/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026/hf_cache PYTHONNOUSERSITE=1; unset PYTHONPATH
C=$B/cand; O=$B/outputs; L=$B/logs; mkdir -p $O/screen $O/confirm $O/train $L
MAXPAR=${MAXPAR:-8}
log() { echo "$(date '+%F %T %Z') $*" | tee -a $B/sched.log; }
free_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1}'; }
declare -A FAILS=()
run_phase() {  # $1=phase(screen|confirm): 12 Task2Vec jobs
  local phase=$1 seed; if [ $phase = screen ]; then seed=42; else seed=1042; fi
  local jobs=(); for j in 0 1 2 3 4 5; do for k in low high; do jobs+=("$k$j"); done; done
  declare -A pg=(); declare -A pj=()
  while :; do
    for p in "${!pg[@]}"; do if ! kill -0 $p 2>/dev/null; then wait $p; a=${pj[$p]}; unset 'pg[$p]'; unset 'pj[$p]';
        [ -e $O/$phase/${a}_seed${seed}.json ] && log "DONE t2v $phase $a" || { FAILS[$phase$a]=$(( ${FAILS[$phase$a]:-0} + 1 )); log "FAILED t2v $phase $a (attempt ${FAILS[$phase$a]}); see $L/t2v_${phase}_$a.log"; }; fi; done
    local left=0
    for a in "${jobs[@]}"; do
      [ -e $O/$phase/${a}_seed${seed}.json ] && continue
      [ ${FAILS[$phase$a]:-0} -ge 2 ] && continue
      left=1
      busy=0; for p in "${!pj[@]}"; do [ "${pj[$p]}" = "$a" ] && busy=1; done; [ $busy = 1 ] && continue
      [ ${#pg[@]} -ge $MAXPAR ] && break
      g=""; for c in $(free_gpus); do used=0; for p in "${!pg[@]}"; do [ "${pg[$p]}" = "$c" ] && used=1; done; [ $used = 0 ] && { g=$c; break; }; done
      [ -z "$g" ] && break
      log "launch t2v $phase $a on GPU $g"
      ( CUDA_VISIBLE_DEVICES=$g $PY $E11/run_exp_a2_baselines_modern.py --cache_dir $C/t2v_$phase --out_dir $O/$phase --corpora $a --max_batches 20 --seeds $seed --skip_baselines > $L/t2v_${phase}_$a.log 2>&1 ) &
      pg[$!]=$g; pj[$!]=$a
      sleep 20
    done
    [ $left = 0 ] && [ ${#pg[@]} -eq 0 ] && break
    sleep 30
  done
  log "phase $phase finished"
}
log "Exp 15 scheduler start pid $$"
run_phase screen
run_phase confirm
$PY $B/gate.py $O $C/pairs_meta.json $O/gate.json | tee $B/gate.txt
log "gate evaluated"
if grep -q "incomplete" $B/gate.txt; then log "gate incomplete (missing Task2Vec outputs); stopping before training"; exit 2; fi
if grep -q "NO_TRAIN" $B/gate.txt; then
  $PY $B/analyze_exp15.py $O/gate.json $O/train $O/exp15_results.json | tee $B/analysis.txt; log "GATE FAILED: no training. EXP15_DONE"; exit 0
fi
log "GATE PASSED: waiting for $B/TRAIN_OK (created after gate results are committed)"
while [ ! -e $B/TRAIN_OK ]; do sleep 60; done
mapfile -t PASSED < <($PY -c "import json; [print(j) for j in json.load(open('$O/gate.json'))['passed_pairs']]")
jobs=(); for j in "${PASSED[@]}"; do for k in low high; do jobs+=("$k$j $j"); done; done
declare -A tg=(); declare -A tj=(); declare -A tf=()
while :; do
  for p in "${!tg[@]}"; do if ! kill -0 $p 2>/dev/null; then wait $p; a=${tj[$p]}; unset 'tg[$p]'; unset 'tj[$p]';
      ls $O/train/${a}_s*.json >/dev/null 2>&1 && log "DONE train $a" || { tf[$a]=$(( ${tf[$a]:-0} + 1 )); log "FAILED train $a (attempt ${tf[$a]}); see $L/train_$a.log"; }; fi; done
  left=0
  for jj in "${!jobs[@]}"; do
    set -- ${jobs[$jj]}; a=$1; s=$2
    [ -e $O/train/${a}_s${s}.json ] && continue
    [ ${tf[$a]:-0} -ge 2 ] && continue
    left=1
    busy=0; for p in "${!tj[@]}"; do [ "${tj[$p]}" = "$a" ] && busy=1; done; [ $busy = 1 ] && continue
    [ ${#tg[@]} -ge $MAXPAR ] && break
    g=""; for c in $(free_gpus); do used=0; for p in "${!tg[@]}"; do [ "${tg[$p]}" = "$c" ] && used=1; done; [ $used = 0 ] && { g=$c; break; }; done
    [ -z "$g" ] && break
    log "launch train $a seed $s on GPU $g"
    ( CUDA_VISIBLE_DEVICES=$g $PY $B/train_eval.py --data $DATA --out $O/train --p_pubmed 0.5 --seed $s --tag $a --uspto_bin $C/${a}_uspto.bin --pubmed_bin $C/${a}_pubmed.bin > $L/train_$a.log 2>&1 ) &
    tg[$!]=$g; tj[$!]=$a
    sleep 20
  done
  [ $left = 0 ] && [ ${#tg[@]} -eq 0 ] && break
  sleep 30
done
$PY $B/analyze_exp15.py $O/gate.json $O/train $O/exp15_results.json | tee $B/analysis.txt
log "EXP15_DONE"
