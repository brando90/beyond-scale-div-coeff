# Experiment 19 results — Prospective Task2Vec selection on fresh domain pairs, 12-31-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/results.md>

Created: 12-31-2026 01:58 CST. Last updated: 12-31-2026 02:05 CST.

**TLDR:** As of 12-31-2026, choosing training data by the highest Task2Vec diversity coefficient did **not** beat random selection or a unigram-entropy baseline on held-out loss. It lost to random selection by +0.231 nats on average. The Task2Vec ranking also failed to reproduce on independent draws. All three preregistered hypotheses are **not supported**, and the gate failed.

## What ran

- **Plan:** [`PREREG.md`](PREREG.md), committed at [`270656b`](https://github.com/brando90/beyond-scale-div-coeff/commit/270656b7949da770d7fd990273b04eabb68447bf) before any download, scoring or training. No interim tests.
- **Data:** four fresh Pile domains (court opinions, NIH grant abstracts, Hacker News threads, GitHub code) in two disjoint pairs. Each domain has 2,048 held-out test passages and 12,288 pool passages of exactly 128 GPT-2 tokens. File and array hashes are in [`prep_meta.json`](prep_meta.json).
- **Candidates:** 8 levels of cluster coverage (m = 1…8 of the 8 TF-IDF k-means clusters per domain) × 3 independent replicates × 2 pairs = 48 training sets. Each has 2,048 passages (262,144 tokens, exactly 50% per domain). Level m = 8 is uniform random selection.
- **Compute:** 576 frozen-GPT-2 Task2Vec embeddings and 48 six-layer GPT-2 runs (400 steps, 1,638,400 tokens each). Most ran on one H200 (skampere2 GPU 5); 6/48 embedding jobs ran on one RTX A4000 (mercury1 GPU 6). mercury2 was fully occupied by other jobs. Coverage is 48/48 candidates and 6/6 units. Paid API spend $0.00.

## Preregistered outcomes

| Test | Statistic | Result | Holm p | Verdict |
|---|---|---|---:|---|
| Gate G: T2V rank reproduces on independent draw B | Spearman ρ(A, B) across 8 levels | median 0.607 (needs ≥ 0.7); ρ ≥ 0.5 in 4/6 units (needs 5/6) | — | **FAILED** |
| H1: T2V pick beats random (m = 8) | CE(T2V pick) − CE(random), nats | 0/6 wins (2 ties); mean **+0.231** [+0.109, +0.352] | 1.000 | **Not supported** |
| H2: T2V pick beats unigram-entropy pick | CE(T2V pick) − CE(L1 pick), nats | 2/6 wins (1 tie); mean +0.124 [−0.022, +0.270] | 1.000 | **Not supported** |
| H3: T2V predicts CE beyond unigram entropy | within-unit β on z(T2V), nats per SD | β = −0.0145, permutation p = 0.284 | 0.852 | **Not supported** |

Intervals are 95% percentile bootstrap intervals over the 6 units. Replicates within a pair share the test set and clusters, so these intervals understate uncertainty. Raw sign-test p-values: H1 1.000, H2 0.891.

## Descriptive results (not tested)

- **Random selection had the lowest held-out loss in 6/6 units.** Mean CE fell monotonically with cluster coverage: 5.584 nats at m = 1 down to 4.956 at m = 8. This is expected here because the test passages are an independent sample from the same pools. In this design the best possible rule is to match coverage, and random selection does that by construction.
- **The Task2Vec direction flips between pairs.** For court opinions + NIH abstracts, T2V rose with coverage (ρ with CE −0.905, −0.524, −0.881). Unigram entropy tracked CE more closely (−0.881, −0.976, −1.000). For Hacker News + GitHub, T2V peaked at m = 2 and *fell* with coverage (ρ with CE +0.762, +0.929, +0.762). There T2V picked m = 2 in 3/3 replicates, costing 0.32–0.39 nats against random.
- **Range is small.** T2V spanned 0.0103–0.0182 within a unit, compared with values of 0.211–0.254.
- **Distinct-bigram baseline (L2).** T2V beat the L2 pick in 4/6 units (mean T2V − L2 = −0.016 nats). L2 picked m = 1 in 3/3 Hacker News + GitHub replicates.
- **C4 transfer.** C4 CE was 8.54–8.81 nats across levels, consistent with a 1.6M-token model far from general web text.

## Interpretation

At this scale, Task2Vec diversity is not a reliable *selection* rule. Its ranking of candidate subsets reproduced on independent draws with ρ ≥ 0.7 in only 2/6 units. Where it disagreed with random selection it was always worse, and it pointed in opposite directions on the two domain pairs. Unigram entropy predicted held-out loss at least as well. This supports the paper's narrower framing of Task2Vec as a probe-dependent measurement of variability, not a data-selection objective. The result is limited to a 6-layer model, 262,144 unique tokens per candidate, frozen probes and two domain pairs. Larger models or in-distribution targets other than the pool distribution could behave differently.

## Deviations and incidents (no change to the plan)

- The seven free mercury2 GPUs seen during planning were taken by other jobs before launch, so all GPU work moved to skampere2 GPU 5 and mercury1 GPU 6. The code and settings were unchanged.
- The mercury1 `veribench` environment could not import GPT-2, so its embedding shard used the `pbg_exp32` environment there (PyTorch 2.5.1, Transformers 4.57.6). The skampere2 workers used PyTorch 2.7.0 and Transformers 4.55.4. The 6 affected embedding jobs are recorded per receipt.
- Training shard 3 (12 runs) ran out of GPU memory during evaluation twice: on the shared A4000 and on the then-crowded H200. Following the plan's identical-settings retry rule, it reran on the H200 after the other training workers exited, split into two workers. The evaluation chunk size and all settings were unchanged. No completed cell was rerun or discarded.
- The replay script compares floating-point results with tolerance 1e-9, because least squares differed in the last digits between the cluster and the laptop.

## Reproduce

```bash
python3 verify_numbers.py   # replays the gate and all tests from summary.json (stored 12x12 distance matrices)
python3 -m pytest -q ../../tests/test_exp19_selection.py
```

For a full rerun: `prep.py --raw <dir with the four parquet files> --out data`, then `launch.sh` with `gpu_jobs.py`, then `analyze.py out data summary.json`. Receipts with per-vector SHA-256 hashes are in `receipts/t2v/`. Per-run training logs and losses are in `receipts/train/`. Raw vectors (about 300 MB) are not committed. They remain at `/lfs/skampere2/0/brando9/bsdc_exp19_31Dec2026/out/t2v/`.
