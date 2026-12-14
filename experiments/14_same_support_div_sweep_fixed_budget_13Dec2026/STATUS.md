# Exp 14 STATUS: as of Mon 14 Dec 2026, 00:10 PT

## Done
- Exp 13 (clean-coefficient re-test): **INCONCLUSIVE** under the pre-registered rule (results 9ad8dc4; t-interval
  addendum 25e82ec). The mixture beats the best single domain on C4 in 15/15 configs (−0.129 nats, t-CI [−0.171, −0.086]),
  but the only domain-addition-free contrast (PubMed−USPTO, GPT-2, C4) is −0.065 [−0.165, +0.034].
- Exp 14 protocol 5581f3b → mega-QA (Gemini 4 Carbon High + Claude Opus 5.5 High via agy; `qa/`) → **amendment A1
  a2e9682, committed before any run**: fixed p = 0.5, LOW-diversity (k-means cluster subsets) vs HIGH-diversity
  (random subsets) at 15M matched unique tokens; 2 draws × 2 seeds; token-window Task2Vec manipulation check (gap ≥ 0.012).
- Data on mercury2 (`/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026/data`): 60M train tokens each USPTO/PubMed; C4 val 2M;
  WikiText-103 val 250k; all 8 A1 subset bins built (low-div draws: USPTO clusters [3,12,15] / [0,9,1], disjoint).
- `analyze_exp14.py` validated on synthetic data (recovers the planted effect). A1 analysis = paired t_3 on
  Δ = CE(LOW) − CE(HIGH), per PROTOCOL.

## Running (SNAP mercury2, no Slurm; plain PIDs)
- `prep_subsets.py` PID 2332531: writing the token-window Task2Vec caches (2/9 done); ETA ~00:30 PT.
- `sched_A1.sh` PID 2332532: polite scheduler. Launches each job only on a **fully free** GPU (<1000 MiB used); never
  shares. Launch log: `logs/sched_A1_launches.log`.
- **No training has started.** All 10 mercury2 GPUs are held by other jobs (compel_exp07 queue on GPUs 0–7; lean4ai SFT
  on 8–9). Every other SNAP GPU is busy too; skampere3 GPUs 2/4 are another user's gpu_hold reservation (not used).
- ETA: unknown, depends on GPUs freeing. Once ≥1 GPU is free: primary 8 runs × ~30–40 min + 4 Task2Vec × ~25 min ≈ 6–7
  GPU-h (≈3.5 h on 2 GPUs); then the secondary sweep, 10 runs + 5 Task2Vec ≈ 7 GPU-h.
- Risk: mercury2 /lfs has 2.6 GB free (other users filling it); Exp 14 needs <0.5 GB more.

## Next
1. When the primary 8 runs + 4 Task2Vec land: run `analyze_exp14.py`-style A1 analysis, write results.md with the A1 verdict.
2. If mercury2 stays full by morning, copy `data/` (≈0.4 GB) to skampere3 (/lfs 6 TB free; venv built at
   `/lfs/skampere3/0/brando9/bsdc_exp14_13Dec2026/venv`) and run a second scheduler there.
3. Paper: rescope the claim to "the mixture beats single domains; diversity is correlational" (QA consensus) unless A1 says SUPPORTED.

## Numbers so far (Exp 14)
None. No training or Task2Vec values exist yet.
