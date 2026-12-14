# Exp 14 — Same-support diversity sweep: does Task2Vec diversity predict held-out CE beyond domain coverage? (13 Dec 2026)

**Status: PRE-REGISTERED before any Exp 14 training or diversity numbers exist.**
Motivation: Exp 13 (commit 9ad8dc4) was INCONCLUSIVE. The USPTO+PubMed mixture beats both single
domains on held-out CE in 15/15 configs, but with only three diversity levels, the mixture is also the
only arm that covers both domains, so "higher diversity" and "two-domain coverage" are confounded.

## Design
Hold domain support fixed (USPTO ∪ PubMed) and vary the PubMed token fraction
p ∈ {0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00}. All interior arms (0 < p < 1) contain both domains, but their
Task2Vec diversity differs (expected to peak near balance). If held-out CE keeps improving with diversity
among the interior arms, beyond a linear domain-proportion trend, that favors the diversity reading. If
any interior mixture captures the benefit regardless of its diversity, that favors coverage.

- Model: GPT-2 architecture, n_layer 6, n_embd 512, n_head 8, ctx 512, GPT-2 tokenizer (~45M params incl.
  embeddings), dropout 0, AdamW (0.9, 0.95), wd 0.1, lr 6e-4, 100 warmup steps, cosine to 10%, bf16 autocast,
  batch 64×512 tokens. **Fixed budget: 50M training tokens per run** (1,525 steps). Identical for all arms.
  (If the smoke test shows throughput too low to finish overnight, the budget may be lowered for **all** arms
  *before any arm's eval is seen*; any change is recorded in results.md.)
- Data: Pile `uspto` and `pubmed` parquet shards (the same URLs as `src/diversity/pile_subset_urls.py`),
  60M train tokens each. Each training row is drawn from PubMed with probability p, otherwise from USPTO,
  as a random 513-token window.
- Seeds: 2 per arm (seed sets init + data order) → 14 runs. Queued on mercury2 GPUs 8–9 (A4000 16 GB).
- Held-out evals (never trained on by any arm): C4 en validation (first 2M tokens of shard 0) =
  **primary**; WikiText-103 validation = **secondary**; in-domain USPTO/PubMed val (disjoint docs) = reported
  only. CE = mean token NLL over non-overlapping 512-token windows.
- Diversity per arm: Task2Vec diversity coefficient computed with **the unmodified Exp 11 A2 pipeline**
  (`run_exp_a2_baselines_modern.py --skip_baselines`, GPT-2 probe, explicit 5-epoch head fine-tune, seed 42,
  20 batches × 512 docs). Documents come from held-out pools disjoint from the training tokens:
  round(p·10240) PubMed docs plus the rest USPTO, shuffled. Arms p=0, 0.5, 1 also serve as a consistency check
  against Exp 11 clean values (0.1609 / 0.1799 / 0.1729).

## Pre-registered analysis
Let CE_C4(r) be the C4-val CE of run r and div(arm) the Task2Vec coefficient of its arm.
- **P1 (primary).** Interior arms only (p ∈ {.10, .25, .50, .75, .90}; 10 runs). OLS: CE = α + β·div + γ·p + ε.
  Report β with 95% CIs from (i) HC3 standard errors and (ii) an arm-level cluster bootstrap (B = 10,000, seed 0;
  resample arms, keeping each arm's two seeds together).
- **P2.** The same model on WikiText-103.
- **P3 (replication of Exp 13 at small scale).** Seed-averaged CE_C4(p=.5) − min(CE_C4(p=0), CE_C4(p=1)), with a
  seed-paired difference and its range.
- **P4 (descriptive).** Spearman ρ(div, CE) across all 7 arms (seed-averaged), for C4 and WikiText; a plot of CE vs p
  and CE vs div.

## Decision rule (fixed now)
- **SUPPORTED** (diversity predicts CE beyond domain coverage): β < 0 with **both** P1 CIs excluding 0, and the
  P2 point estimate is β < 0.
- **NOT SUPPORTED** (coverage, not diversity): the P1 HC3 CI includes 0, or β > 0.
- **AMBIGUOUS**: anything else (e.g. HC3 excludes 0 but the bootstrap does not).
Caveats fixed in advance: one domain pair; a small model at 50M tokens; 5 interior diversity levels; div and p
are partly collinear (div is roughly concave in p), so if VIF(div) > 10, report β as unidentifiable → AMBIGUOUS.

## Artifacts
`prep_data.py`, `train_eval.py`, `run_all.sh`, `analyze_exp14.py` (written after the runs finish, implementing
exactly the rule above); per-run JSON plus per-window NLL `.npy` files in `outputs/`; Task2Vec outputs in
`outputs/t2v/`. Compute: SNAP mercury2 GPUs 8–9 only (GPUs 0–7 belong to another job and are not touched).

## Execution log (append-only)
- 13 Dec 2026, ~23:20 PT: data prep finished on mercury2. USPTO: 60M train tokens (89,469 docs); PubMed: 60M (204,233 docs);
  1M in-domain val tokens each; C4 val: 2M tokens; WikiText-103 val: 249,750 tokens; 10,240 held-out docs per Task2Vec pool.
- mercury2 GPUs 8–9 were taken by another job (lean4ai SFT) before launch. skampere3 GPUs 2/4 belong to another
  user's gpu_hold reservation, and every other SNAP GPU was busy. So `sched.sh` (a polite scheduler, PID 2316530 on
  mercury2) runs each job only on a fully free mercury2 GPU (<1000 MiB used) and never shares a GPU. The design and budget
  are unchanged.
- `train_eval.py` was made device-agnostic (CPU fallback for a smoke test); training math is unchanged. A CPU smoke
  test on synthetic data passed (init CE ≈ ln 50257).

## Amendment A1 (13–14 Dec 2026, ~00:15 PT): committed BEFORE any Exp 14 training run or Task2Vec value existed
**Why.** Mega-QA (agy: Gemini 4 Carbon High + Claude Opus 5.5 High, independently; reviews in `qa/`) agreed the
original P1 cannot identify a diversity effect. In a p-only sweep, div is a fixed concave function of p, so β just
measures the curvature of CE in p, and ordinary data-mixing laws already predict convex CE(p) with no diversity mechanism.
The VIF > 10 guard can't catch this (corr(div, p) ≈ 0 by symmetry). Both reviewers also flagged a degenerate 5-arm
bootstrap (~10% singular resamples) and a mismatch: Task2Vec pools were mixed by document count, training by token fraction.
No run had started (no free GPU), so the design is amended; the old sweep scheduler was stopped with zero jobs launched.

**New primary design: fixed composition, manipulated diversity.** All primary arms train at p = 0.5 (token windows half
USPTO, half PubMed), 50M training tokens, the same model and optimizer as above, on a matched number of *unique* tokens:
7.5M per domain (15M total, ≈3.3 epochs).
- **LOW_d**: in each domain, docs from randomly drawn k-means clusters (k = 16; sublinear TF-IDF over GPT-2 token ids →
  TruncatedSVD-100 → MiniBatchKMeans, seed 0), starting with 2 clusters and adding random clusters until ≥ 7.5M tokens.
  Draws d ∈ {0, 1} use disjoint clusters.
- **HIGH_d**: in each domain, random docs from all clusters, truncated to 7.5M tokens.
- 2 draws × 2 seeds × {LOW, HIGH} = 8 runs. Code: `prep_subsets.py`, `train_eval.py --tag/--uspto_bin/--pubmed_bin`.
- **Task2Vec (manipulation check)**: the unmodified Exp 11 A2 pipeline on 10,240 decoded 512-token windows sampled from each
  arm's own training stream (fixes the doc-vs-token mismatch).
  **Manipulation passes iff div(HIGH_d) − div(LOW_d) ≥ 0.012 for both d** (0.012 = the PubMed−USPTO gap from Exp 13).

**New decision rule** (Δ_ds = CE_C4(LOW_d, s) − CE_C4(HIGH_d, s); 4 pairs; t_3 95% CI):
- **SUPPORTED** (more diversity → lower held-out CE at fixed domain composition and unique-token budget): the manipulation
  passes, mean Δ > 0, 4/4 pairs > 0, the t_3 CI excludes 0, and mean Δ on WikiText-103 is > 0.
- **NOT SUPPORTED**: the manipulation passes and either the t_3 CI upper bound < +0.02 nats (equivalence: no practically
  relevant benefit) or mean Δ < 0 with a CI excluding 0.
- **AMBIGUOUS**: the manipulation fails, or anything else.

**Secondary (descriptive only; no diversity inference):** sweep p ∈ {0, .25, .5, .75, 1} × 2 seeds (p = .10/.90 dropped),
which replicates the Exp 13 mixture advantage at small scale (P3), plus token-window Task2Vec per sweep arm.
The original P1/P2 regression is demoted to descriptive and reported with its known non-identifiability.
**Known caveats:** one domain pair; LOW vs HIGH also differ in which topics they cover (two disjoint random cluster draws
partly address this); a small model / 50M tokens; n = 4 pairs.
Outputs: `outputs_A1/` (mercury2 `/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026/outputs_A1`). Scheduler: `sched_A1.sh`
(fully free GPUs only).

## Execution note (14 Dec 2026, ~02:20 PT; no Exp 14 result existed)
The first two A1 launches (high0_s0, low0_s0) crashed with CUDA OOM at step 0 on 16 GB A4000s. `train_eval.py` now uses
gradient accumulation (`--micro_bs 16`): same 64-row batch, same data RNG stream, micro-batch losses weighted by rows/64,
so each optimizer step matches the full-batch step up to floating-point summation order. Eval chunks go from 32 to 16
windows. The design, budget, and decision rule are unchanged. Scheduling moved to `sched_A1v2.sh` (mercury2 + skampere3,
fully free GPUs only; shared /dfs claims; outputs at `/dfs/scratch1/brando9/bsdc_exp14_13Dec2026/outputs_A1`).
