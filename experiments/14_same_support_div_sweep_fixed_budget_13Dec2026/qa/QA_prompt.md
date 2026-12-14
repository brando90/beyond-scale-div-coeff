Hey, Brando here. I need a hard, adversarial mega-QA review of two things from my beyond-scale-div-coeff project (TMLR #10746, "diversity coefficient beyond scale"). Be blunt. I want problems found, not praise.

(A) Exp 13 results (pasted below): a pre-registered re-test of my main hypothesis using clean Task2Vec coefficients. The verdict under the pre-registered rule is INCONCLUSIVE. Check:
 1. Is INCONCLUSIVE the correct application of the decision rule, or should it be CONFIRMED or REFUTED?
 2. Are the stats sound? (Within-config FE slope; the cluster bootstrap over 15 configs resampling per-config sxy/sxx; exact sign tests; a paired document bootstrap.) Anything anti-conservative?
 3. Is the "diversity vs domain coverage" confound framing right? What claim can I honestly make in the paper today?
(B) Exp 14 protocol (pasted below): a same-support USPTO/PubMed proportion sweep to break that confound. Check:
 4. Does the design actually identify a diversity effect separately from domain coverage, given that div is roughly concave in p? Is CE ~ div + p with 5 interior arms × 2 seeds enough, or is it underpowered or unidentifiable? Suggest the single most important fix that keeps it runnable overnight on 2 A4000s.
 5. Is the decision rule fair (not rigged toward SUPPORTED)?
(C) 6. Publishability verdicts, given an honest scoping of the claims: arXiv preprint, Stanford SDR deposit, TMLR resubmission. One line each.

Output format: numbered answers 1–6, each at most 5 lines, then one line "OVERALL: GO / GO-AFTER-FIXES / NO-GO" with the top 3 fixes. Keep the whole answer under 600 words.

===== Exp 13 results.md =====
# Exp 13 results — clean-coefficient re-test of "diversity beyond scale" (13 Dec 2026)

Protocol (pre-registered before any numbers were computed): `PROTOCOL.md`, commit d005d97.
Code: `analysis_exp13.py` (parses `paper_latex/TMLR_2026_BeyondScale/99_appendix.tex` tables
`tab:div_vs_ce_val` / `tab:div_vs_ce_val_cont` directly; CE = ln(ppl), max gap to printed CE 0.0094;
asserts 45 rows / 15 configs). Raw outputs: `outputs/exp13_results.json`, `outputs/A3_per_config_slopes_{c4,owt2}.csv`,
`data/ce_tables_8_9.csv`, `outputs_run.log`. Run on skampere3 (CPU only), cluster bootstrap B=10,000, seed 0.

Clean Task2Vec coefficients (Exp 11 A2, disjoint batches): USPTO 0.1609, PubMed 0.1729, Mix 0.1799.
Legacy coefficients: 0.158 / 0.168 / 0.195.

## Verdict (pre-registered rule): **INCONCLUSIVE**

All CONFIRMED criteria hold **except** `A2 gpt2_8 C4 PubMed−USPTO CI<0`
(−0.0654 [−0.1507, +0.0002]). No REFUTED criterion fires.

## A1 — within-config fixed-effects slope of CE on clean div (nats per unit div; 95% cluster-bootstrap CI)

| subset | C4 | OWT2 |
|---|---|---|
| all15 | −11.95 [−15.02, −9.12] | −15.59 [−21.66, −10.65] |
| gpt2_8 (primary) | −11.10 [−15.44, −7.67] | −16.89 [−27.14, −8.64] |
| llama_7 | −12.92 [−17.49, −8.72] | −14.11 [−18.48, −9.72] |

Legacy coefficients give ~half the slope (all15: C4 −6.08 [−7.38, −4.83]; OWT2 −6.86 [−9.15, −4.82]),
because legacy div spread (0.037) is ~2× the clean spread (0.019). Per +0.01 clean div: −0.11 to −0.17 nats.

## A2 — paired contrasts (mean ΔCE nats, 95% CI, #neg/#pos, exact two-sided sign test)

gpt2_8:

| contrast | C4 | OWT2 |
|---|---|---|
| Mix−USPTO | −0.224 [−0.302, −0.160], 8/0, p=0.0078 | −0.317 [−0.502, −0.165], 8/0, p=0.0078 |
| Mix−PubMed | −0.159 [−0.197, −0.121], 8/0, p=0.0078 | −0.092 [−0.164, −0.020], 6/2, p=0.29 |
| Mix−best single | −0.151 [−0.183, −0.118], 8/0, p=0.0078 | −0.092 [−0.164, −0.020], 6/2, p=0.29 |
| PubMed−USPTO | −0.065 [−0.151, +0.0002], 5/3, p=0.73 **(fails)** | −0.225 [−0.439, −0.075], 8/0, p=0.0078 |

all15: C4 Mix−best −0.129 [−0.169, −0.094], 15/0, p=1e-4; C4 PubMed−USPTO −0.100 [−0.162, −0.044], 11/4, p=0.12.
OWT2 Mix−best −0.077 [−0.137, −0.021], 10/5, p=0.30; OWT2 PubMed−USPTO −0.211 [−0.332, −0.112], 14/1, p=0.001.
llama_7 OWT2 Mix−best −0.061 [−0.159, +0.020], 4/3.

## A3 — scale interaction
Spearman(per-config slope, log params), C4 all15: −0.37 [−0.78, 0.15]; vs log tokens: 0.20 [−0.38, 0.71].
All CIs include 0: no evidence the effect shrinks (or grows) with scale in this range.

## A4 — ranks
15/15 configs have a negative per-config slope on both C4 and OWT2; perfect rank order (ρ=−1)
in 11/15 (C4) and 9/15 (OWT2).

## A5 — Exp 08 per-document C4 NLL (20k docs, paired document bootstrap)
Released HF checkpoints (not the paper tables). gpt2-204M mix and gpt2-810M-2.2B mix HF artifacts are
excluded: their `wte` weights are byte-identical to the USPTO checkpoints (upload error).
Mix beats both components in all 5 valid GPT-2 families (e.g. 117M-2.2B Mix−PubMed −0.177 [−0.182, −0.172]).
PubMed−USPTO on C4 is **positive** (PubMed worse) in 3 families: 117M +0.036 [0.030, 0.043];
51M-1.31B +0.057 [0.050, 0.063]; 51M-557M +0.061 [0.054, 0.068]; ≈0 at 345M (+0.0008 [−0.005, 0.007]);
negative at 1.5B-180M (−0.289) and 204M (−0.121).

## Interpretation
The mixture advantage is large and robust (15/15 configs on C4). But the only diversity contrast that does
not also add a second domain (PubMed vs USPTO, Δdiv=0.012) is inconsistent on C4, and with three diversity
levels from one domain pair the data cannot separate "higher Task2Vec diversity" from "training covers two
domains". The defensible claim today: *at fixed scale, the more diverse two-domain mixture gives lower
held-out CE than either single domain, consistent with — but not proof of — a diversity effect.*

## Caveats
3 diversity levels, one domain pair; single seed per GPT-2 config; A5 uses HF artifacts (two corrupt mix
uploads excluded); the paper tables are the only source for A1–A4.

## Resolution
Exp 14 (same-support USPTO/PubMed proportion sweep at a fixed token budget, multiple seeds), which varies
div while holding domain support fixed.

===== Exp 14 PROTOCOL.md =====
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
