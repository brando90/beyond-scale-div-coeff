# Wave 3 checkpoint — Experiment 18, 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/CKPT_exp18_wave3.md>

Created: 12-30-2026 18:29 CST
Last updated: 12-30-2026 18:44 CST

## Goal
Separate responses to order and domain with unigram-matched interventions for TMLR #10746. As of 12-30-2026 18:29 CST the plan is frozen.
## What ran
Read Wave 2 at 9718ef9 (129/129, no surviving process). Preregistered at 76254fb. Owner and notifier Codex (personal-codex / codexd). Stanford Claude then authorized Cursor fallback for one review. Stanford five-hour meter reported zero in an earlier snapshot, recheck at review. No billed calls.
## Results
160/160 vectors verified, 4/4 tests supported, each positive in 10/10 quartets (Holm p=0.00390625). Blocks-only domain gap dropped 0.00986 [0.00964, 0.01012]. All eight devices released. Cost $0.00.
## Stuck / blocked
Nothing.
## Next steps
1. Run python3 experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/verify_numbers.py to replay the results. Rebuild both manuscripts, the report and the anonymous packet, then check the light review.
## Brando to-do
None for collection.
## Log
12-30-2026 18:28 CST -- Plan pushed before any new outcomes.
12-30-2026 18:29 CST -- Verified cache checksums, live gateway and reused connections. Slurm queue empty via controller. No new environment required.
12-30-2026 18:31 CST -- all eight workers launched in bsdc18_order on empty mercury2 devices 0–7. The first eight natural-order fits finished. One took 66.1 seconds with a 3,852 MiB peak. No tests run yet.
12-30-2026 18:35 CST -- 16/40 batches have all four vectors, covering 8,192 rows. The first four deterministic checks passed on a small hand-computed example and test arrays. Primary inference remains pending.
12-30-2026 18:38 CST -- 24/40 matched batches have finished across both sources. Five-epoch and frozen settings each have 48/80 vectors. All test decisions remain locked.
12-30-2026 18:41 CST -- 32/40 batches have finished. Both sources are represented. No partial-sample tests were run.
12-30-2026 18:44 CST -- Collected all 160 vectors, 1.70 device-hours, raw replay and 16 tests passed. Exit 0 and no worker processes on mercury2.
