# Exp 14 STATUS: as of Mon 14 Dec 2026, 08:35 PT (scheduled check, task DCAB-7)

## Summary
**H1 (amendment A1) verdict: AMBIGUOUS — the pre-registered manipulation check failed.** See `results.md`.
- Done: 8/8 primary runs, 4/4 primary Task2Vec, 10/10 sweep runs, 1/5 sweep Task2Vec (p=0.50).
- Task2Vec gap div(HIGH) − div(LOW): d=0 −0.0193 (reversed), d=1 +0.0096 (needs ≥ 0.012 for both).
- C4 Δ = CE(LOW) − CE(HIGH): mean −0.070, t_3 CI [−0.507, +0.367] (nominal), 2/4 > 0; WikiText +0.006.
- P3 (descriptive): p=0.5 mixture − PubMed-only on C4 = −0.105 nats (seeds −0.063, −0.147).
- Mega-QA: Gemini 4 Carbon High and Codex both AGREE with AMBIGUOUS; Claude unavailable (quota). Fixes applied.
- Remaining: sweep Task2Vec p = 0, .25, .75, 1 (descriptive only). No claim was filed for them on /dfs as of 08:10 PT;
  the skampere3 scheduler (PID 2728452) could not be checked directly because the shared SNAP reconnect cooldown
  blocked a new skampere3 connection.

---
# Previous status (02:42 PT)

## Summary
**No Exp 14 numbers exist yet. 0/8 primary runs and 0/4 Task2Vec checks are done.** H1 (amendment A1) verdict: PENDING.

## What happened overnight
- 01:12 and 01:18 PT: GPUs 5 and 4 briefly came free on mercury2, so `sched_A1.sh` launched `high0_s0` and `low0_s0`.
  **Both crashed at step 0 with CUDA OOM** on the 16 GB A4000s: the fp32 logits of a full 64×512×50257 batch alone are 6.6 GB.
  The old scheduler only skipped jobs whose JSON existed and never retried, so these two were lost silently.
- ~02:15 PT: stopped `sched_A1.sh` (PID 2332532) before it could launch more doomed jobs. `prep_subsets.py` had already
  finished (`SUBSETS_READY`; all 9 token-window Task2Vec caches written).

## Fix (implementation only; design, math, and data stream unchanged)
- `train_eval.py`: gradient accumulation, `--micro_bs 16` (default). Each optimizer step still uses the same 64-row batch
  drawn from the same RNG stream; each micro-batch loss is weighted by rows/64, so the gradient equals the full-batch
  gradient up to floating-point summation order. Eval chunk lowered from 32 to 16 windows (no-grad; CE unchanged).
  The pre-fix version is kept on mercury2 as `train_eval.pre_microbatch.py`.
- A GPU smoke test of the fix has **not** run yet (no free GPU; an attempt on mercury2 GPU 8 hit OOM only because another
  of Brando's jobs, lean4ai SFT, took that GPU seconds earlier; that attempt was killed after the OOM and left nothing behind).

## Running now (2 polite schedulers, `sched_A1v2.sh`)
- mercury2 PID 2492788 and skampere3 PID 2728452. Each launches a job only on a **fully free** GPU (<1000 MiB used), never
  shares, and never touches other jobs. Cross-host claims and all outputs live on shared
  `/dfs/scratch1/brando9/bsdc_exp14_13Dec2026/{claims,outputs_A1}`. A failed job releases its claim and is retried once
  (max 2 attempts). Launch/DONE/FAILED log: `/dfs/scratch1/brando9/bsdc_exp14_13Dec2026/sched_A1v2_launches.log`.
- Task2Vec jobs run only on skampere3 (mercury2 /lfs has ~0.7 GB free and Task2Vec loads the GPT-2 probe into HF_HOME).
  skampere3 copy of the data + Exp 11 A2 pipeline was staged via /dfs (`stage/`, md5-checked); the skampere3 venv's
  pyarrow was pinned to 16.1.0 so `datasets` imports with numpy 1.26 (`T2V_IMPORT_OK`).
- Job order: primary 8 runs (+4 Task2Vec after seed 0), then the secondary sweep (10 runs + 5 Task2Vec).

## Blocker
**No fully free GPU on any SNAP node at 02:20–02:42 PT.** mercury2: all 10 A4000s held by Brando's own compel_exp07
(GPUs 0–7) and lean4ai SFT (8–9). skampere3: all 8 B200s in use (rschaef, vmadan incl. the GPUs 2/4 hold, alexspan,
yallouah, plus Brando's vLLM). mercury1, skampere1, skampere2: also all occupied. Disk: mercury2 /lfs 100% (686 MB free);
/dfs/scratch1 100% (106 GB free). Once one GPU frees: ~30–40 min per run on an A4000 (faster on a B200).

## Next
1. When the 8 primary runs + 4 Task2Vec land: A1 analysis (manipulation check, paired t_3 on Δ = CE(LOW) − CE(HIGH),
   WikiText sign), write results.md with the verdict, mega-QA, commit.
2. Paper: rescope to "the mixture beats single domains; diversity is correlational" unless A1 says SUPPORTED.
