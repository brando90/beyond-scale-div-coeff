# Experiment 19 results — Prospective Task2Vec selection on fresh domain pairs, 12-31-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/results.md>

Created: 12-31-2026 01:58 CST. Last updated: 12-31-2026 02:20 CST, after Light QA.

**TLDR:** As of 12-31-2026, choosing training data by the highest Task2Vec diversity coefficient did **not** beat random selection or a unigram-entropy baseline on held-out loss. It lost to random selection by +0.231 nats on average. The Task2Vec ranking also failed to reproduce on independent draws. All three preregistered hypotheses are **not supported**, and the gate failed. Recomputing the random-selection embeddings on common hardware left every conclusion unchanged.

## What ran

- **Plan:** [`PREREG.md`](PREREG.md), committed at [`270656b`](https://github.com/brando90/beyond-scale-div-coeff/commit/270656b7949da770d7fd990273b04eabb68447bf) before any download, scoring or training. No interim tests.
- **Data:** four Pile sources (court opinions, NIH grant abstracts, Hacker News threads, GitHub code) in two disjoint pairs. No earlier experiment here trained on these pairings. Each domain has 2,048 held-out test passages and 12,288 pool passages of exactly 128 GPT-2 tokens. They are consecutive slices of the same source file: the test passages are the first kept documents, the pool the next ones. File and array hashes are in [`prep_meta.json`](prep_meta.json).
- **Candidates:** 8 levels of cluster coverage (m = 1…8 of the 8 TF-IDF k-means clusters per domain) × 3 replicates × 2 pairs = 48 training sets. Each has 2,048 passages (262,144 training-token positions before repeated epochs, exactly 50% per domain). Level m = 8 is uniform random selection. Replicates are independently seeded draws from the same pool and can share passages. Only draws A and B within a candidate are disjoint.
- **Compute:** 576 frozen-GPT-2 Task2Vec embeddings and 48 six-layer GPT-2 runs (400 steps, 1,638,400 tokens each). Coverage is 48/48 candidates and 6/6 units. Paid API spend $0.00.

## Preregistered outcomes

| Test | Statistic | Result | Holm p | Verdict |
|---|---|---|---:|---|
| Gate G: T2V rank reproduces on independent draw B | Spearman ρ(A, B) across 8 levels | median 0.607 (needs ≥ 0.7); ρ ≥ 0.5 in 4/6 units (needs 5/6) | — | **FAILED** |
| H1: T2V pick beats random (m = 8) | CE(T2V pick) − CE(random), nats | 0/6 wins (2 ties); mean **+0.231** [+0.109, +0.352] | 1.000 | **Not supported** |
| H2: T2V pick beats unigram-entropy pick | CE(T2V pick) − CE(L1 pick), nats | 2/6 wins (1 tie); mean +0.124 [−0.022, +0.270] | 1.000 | **Not supported** |
| H3: T2V predicts CE beyond unigram entropy | within-unit β on z(T2V), nats per SD | β = −0.0145, permutation p = 0.284 | 0.852 | **Not supported** |

Intervals are 95% percentile bootstrap intervals over the 6 units. Replicates within a pair share the test set, clusters and some passages, so these intervals understate uncertainty. Raw sign-test p-values: H1 1.000, H2 0.891.

## Hardware confound and sensitivity analysis (added after Light QA)

The static job split happened to place all six m = 8 (random-selection) embedding jobs on an RTX A4000 with PyTorch 2.5.1 and Transformers 4.57.6. All 42 other embedding jobs and all 48 training runs used one H200 with PyTorch 2.7.0 and Transformers 4.55.4. Because this coincides exactly with the random baseline, we recomputed the six m = 8 embeddings on the H200 setup ([`summary_sensitivity_h200_m8.json`](summary_sensitivity_h200_m8.json), receipts in `receipts/t2v_sensitivity_h200_m8/`). The primary analysis above stays as preregistered. In the sensitivity analysis:

| Test | Primary | All embeddings on H200 |
|---|---|---|
| Gate median ρ (units ρ ≥ 0.5) | 0.607 (4/6), failed | 0.560 (4/6), failed |
| H1 vs random | 0/6, +0.231 [+0.109, +0.352], Holm 1.000 | 0/6, +0.260 [+0.140, +0.352], Holm 1.000 |
| H2 vs unigram entropy | 2/6, +0.124 [−0.022, +0.270], Holm 1.000 | 1/6, +0.152 [+0.019, +0.283], Holm 1.000 |
| H3 slope beyond entropy | −0.0145, Holm 0.852 | −0.0152, Holm 0.830 |

The only changed pick is pair 1, replicate 0, where Task2Vec now picks m = 5 instead of m = 8. Every verdict is unchanged.

## Descriptive results (not tested)

- **Random selection had the lowest held-out loss in 6/6 units.** Mean CE fell monotonically with cluster coverage, from 5.584 nats at m = 1 to 4.956 at m = 8. Test passages are other documents from the same source files, so broad coverage plausibly helps. This design does not establish that random selection is optimal.
- **The Task2Vec direction flips between pairs.** For court opinions + NIH abstracts, T2V rose with coverage (ρ with CE −0.905, −0.524, −0.881; mean −0.770). Unigram entropy had a stronger mean rank correlation with CE (−0.881, −0.976, −1.000; mean −0.952), though not in replicate 0. For Hacker News + GitHub, T2V peaked at m = 2 and *fell* with coverage (ρ with CE +0.762, +0.929, +0.762). There T2V picked m = 2 in 3/3 replicates, costing 0.32–0.39 nats against random.
- **Rule agreement.** T2V and unigram entropy picked the same level in 1/6 units, T2V and distinct bigrams in 1/6, and entropy and distinct bigrams in 3/6.
- **Range is small.** T2V spanned 0.0103–0.0182 within a unit, compared with values of 0.211–0.254.
- **Distinct-bigram baseline (L2).** T2V beat the L2 pick in 4/6 units (mean T2V − L2 = −0.016 nats). L2 picked m = 1 in 3/3 Hacker News + GitHub replicates.
- **C4 transfer.** C4 CE was 8.54–8.81 nats across levels, consistent with a 1.6M-token model far from general web text.

## Interpretation

At this scale, Task2Vec diversity is not a reliable *selection* rule. Its ranking of candidate subsets reproduced on independent draws with ρ ≥ 0.7 in only 2/6 units. Where it disagreed with random selection it was always worse, and it pointed in opposite directions on the two domain pairs. Unigram entropy was at least as predictive on average. This supports the paper's narrower framing of Task2Vec as a probe-dependent measurement of variability, not a data-selection objective. The result is limited to a 6-layer model, 262,144 training-token positions per candidate, frozen probes and two domain pairs. Larger models, or held-out targets unlike the pool sources, could behave differently.

## Deviations, incidents and errata (no change to the plan)

- The seven free mercury2 GPUs seen during planning were taken by other jobs before launch, so all GPU work moved to skampere2 GPU 5 and mercury1 GPU 6. The code and settings were unchanged. The level-specific hardware confound this caused is analyzed above.
- The mercury1 `veribench` environment could not import GPT-2, so its embedding shard used the `pbg_exp32` environment there.
- Training shard 3 (12 runs) ran out of GPU memory during evaluation twice: on the shared A4000 and on the then-crowded H200. Following the plan's identical-settings retry rule, it reran on the H200 after the other training workers exited, split into two workers. The evaluation chunk size and all settings were unchanged. No completed cell was rerun or discarded.
- **Erratum to PREREG.md, line 11.** It says Experiment 15's manipulation "failed in 0/6 pairs". The correct statement is that **0/6 pairs passed**. **Erratum to PREREG.md, lines 5 and 22.** "Four Pile domains that no earlier experiment touched" is too strong. NIH ExPorter and Hacker News appear in the earlier baseline diversity measurements (`paper_latex/TMLR_2026_BeyondScale/02_method.tex`). The correct statement is that no earlier experiment trained on or selected from these pairings. The frozen plan is otherwise unchanged.
- After the results, `analyze.py` gained a guard for constant scores (zero weight instead of division by zero). This does not affect these data. The replay script compares floating-point results with tolerance 1e-9, because least squares differed in the last digits between the cluster and the laptop.

## Reproduce

```bash
python3 verify_numbers.py   # replays the gate, tests, picks, intervals and correlations from summary.json
python3 -m pytest -q ../../tests/test_exp19_selection.py
```

For a full rerun: `prep.py --raw <dir with the four parquet files> --out data`, then `launch.sh` with `gpu_jobs.py`, then `analyze.py out data summary.json`. Receipts with per-vector SHA-256 hashes are in `receipts/t2v/`. Per-run training logs and losses are in `receipts/train/`. [Light QA record](qa/light_qa_12-31-2026.md). Raw vectors (about 300 MB) are not committed. They remain at `/lfs/skampere2/0/brando9/bsdc_exp19_31Dec2026/out/` and `out_sens/`.
