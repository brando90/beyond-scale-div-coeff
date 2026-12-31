# Experiment 18 — Matched token order and domain separation, 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/results.md>

**Status:** RUNNING (started 12-30-2026 18:30 CST)
**Last updated:** 12-30-2026 18:41 CST

As of 12-30-2026 18:29 CST, [the analysis plan](https://github.com/brando90/beyond-scale-div-coeff/commit/76254fb) is frozen. We test order sensitivity on the same patent and biomedical passages with token counts fixed.

| Phase | Status | Count |
|---|---|---:|
| Source checksums | DONE | 2/2 |
| Matched probe vectors | IN PROGRESS | 128/160 |
| Primary tests | PENDING | 0/4 |

As of 12-30-2026 18:31 CST, all eight workers launched in bsdc18_order on empty mercury2 devices 0–7. The first eight natural-order fits finished. One took 66.1 seconds with a 3,852 MiB peak. No tests run yet.

As of 12-30-2026 18:35 CST, 16/40 batches have all four vectors, covering 8,192 rows. The first four deterministic checks passed on a small hand-computed example and test arrays. Primary inference remains pending.

As of 12-30-2026 18:38 CST, 24/40 matched batches have finished across both sources. Five-epoch and frozen settings each have 48/80 vectors. All test decisions remain locked.

As of 12-30-2026 18:41 CST, 32/40 batches have finished. Both sources are represented. No partial-sample tests were run.

**TLDR-end:** [beyond-scale-div-coeff: Wave 3] Collection in progress.
