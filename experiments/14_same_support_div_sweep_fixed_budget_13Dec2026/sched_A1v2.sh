#!/usr/bin/env bash
# Exp 14 A1 polite multi-host scheduler (mercury2 + skampere3), 14 Dec 2026.
# Jobs run only on FULLY free GPUs (<1000 MiB used); never shares a GPU; never touches other jobs.
# Cross-host job claims + outputs live on shared /dfs; a failed job releases its claim (max 2 attempts).
# Task2Vec jobs run only on skampere3 (mercury2 /lfs is ~100% full and Task2Vec downloads the GPT-2 probe).
set -uo pipefail
H=$(hostname -s)
SH=/dfs/scratch1/brando9/bsdc_exp14_13Dec2026
case $H in
  mercury2)  B=/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026;  PY=/lfs/mercury2/0/brando9/compel_exp06/venv/bin/python; T2V_OK=0 ;;
  skampere3) B=/lfs/skampere3/0/brando9/bsdc_exp14_13Dec2026; PY=$B/venv/bin/python; T2V_OK=1 ;;
  *) echo "unsupported host $H"; exit 1 ;;
esac
E11=$B/e11repo/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026
export HF_HOME=$B/hf_cache TMPDIR=$B/tmp PYTHONNOUSERSITE=1; unset PYTHONPATH
D=$B/data; S=$D/subsets; O=$SH/outputs_A1; C=$SH/claims; L=$B/logs
mkdir -p $O/t2v $C $L $TMPDIR
JOBS=()
for s in 0 1; do for d in 0 1; do for k in high low; do JOBS+=("sub $k$d $s"); done; done
  [ $s = 0 ] && for a in high0 low0 high1 low1; do JOBS+=("t2v $a"); done; done
for s in 0 1; do for p in 0.5 0.0 1.0 0.25 0.75; do JOBS+=("sweep $p $s"); done; done
for p in 050 000 100 025 075; do JOBS+=("t2v sweep_p$p"); done
name_of() { set -- $1; case $1 in sub) echo "$2_s$3";; sweep) echo "p$(printf '%03d' $(python3 -c "print(round($2*100))"))_s$3";; t2v) echo "t2v_$2";; esac; }
done_file() { set -- $1; case $1 in t2v) echo "$O/t2v/$2_seed42.json";; *) echo "$O/$(name_of "$*").json";; esac; }
free_gpu() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1}' | while read g; do
  [ -e $TMPDIR/claim_gpu$g ] && [ $(( $(date +%s) - $(stat -c %Y $TMPDIR/claim_gpu$g) )) -lt 240 ] && continue; echo $g; break; done; }
log() { echo "$(date '+%F %T %Z') [$H] $*" | tee -a $SH/sched_A1v2_launches.log; }
run_job() {  # $1=job $2=gpu
  local j="$1" g=$2 n; n=$(name_of "$j"); set -- $j
  case $1 in
    sub)   CUDA_VISIBLE_DEVICES=$g $PY $B/train_eval.py --data $D --out $O --p_pubmed 0.5 --seed $3 --tag $2 --uspto_bin $S/$2_uspto.bin --pubmed_bin $S/$2_pubmed.bin ;;
    sweep) CUDA_VISIBLE_DEVICES=$g $PY $B/train_eval.py --data $D --out $O --p_pubmed $2 --seed $3 ;;
    t2v)   CUDA_VISIBLE_DEVICES=$g $PY $E11/run_exp_a2_baselines_modern.py --cache_dir $D/t2v_cache_A1 --out_dir $O/t2v --corpora $2 --max_batches 20 --seeds 42 --skip_baselines ;;
  esac > $L/A1v2_$n.log 2>&1 < /dev/null
  if [ -e "$(done_file "$j")" ]; then log "DONE [$j] GPU $g"; else
    echo x >> $C/$n.fail; rmdir $C/$n.claim 2>/dev/null; log "FAILED [$j] GPU $g (attempt $(wc -l < $C/$n.fail)); see $L/A1v2_$n.log"; fi
}
while :; do
  pending=0
  for j in "${JOBS[@]}"; do
    n=$(name_of "$j"); set -- $j
    [ -e "$(done_file "$j")" ] && continue
    [ $1 = t2v ] && [ $T2V_OK = 0 ] && { pending=1; continue; }
    [ -e $C/$n.fail ] && [ $(wc -l < $C/$n.fail) -ge 2 ] && continue
    [ -d $C/$n.claim ] && { pending=1; continue; }
    pending=1
    g=$(free_gpu); [ -z "$g" ] && break
    mkdir $C/$n.claim 2>/dev/null || continue   # atomic cross-host claim
    touch $TMPDIR/claim_gpu$g; echo "$H gpu$g $(date)" > $C/$n.claim/who
    log "launched [$j] on GPU $g"
    run_job "$j" $g &
    sleep 60
  done
  [ $pending = 0 ] && { log "SCHED_A1v2 nothing left for this host"; break; }
  sleep 120
done
wait
