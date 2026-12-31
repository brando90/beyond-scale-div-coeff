# Wave 3 checkpoint — Experiment 18, 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/CKPT_exp18_wave3.md>

Created: 12-30-2026 18:29 CST
Last updated: 12-30-2026 18:58 CST

## Goal
Separate responses to order and domain with unigram-matched interventions for TMLR #10746. As of 12-30-2026 18:29 CST the plan is frozen.
## What ran
Read Wave 2 at 9718ef9 (129/129, no surviving process). Preregistered at 76254fb. Owner and notifier Codex (personal-codex / codexd). Stanford Claude Opus 5.5 completed the one requested Light QA pass. No billed calls.
## Results
160/160 vectors verified, 4/4 tests supported, each positive in 10/10 quartets (Holm p=0.00390625). Blocks-only domain gap dropped 0.00986 [0.00964, 0.01012]. All eight devices released. Cost $0.00.
## Stuck / blocked
No experiment or build remains blocked. OpenReview challenged the public forum request and the API returned HTTP 403. Its live status remains unverified. No revision was posted.
## Next steps
The run has finished. No active jobs, polling or unharvested cells remain. For offline replay run `python3 experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/verify_numbers.py` and see [the verification record](qa/light_qa_12-30-2026.md).
## Brando to-do
The anonymous package is ready for the authors' submission decision. The [assessment](../../docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-30-2026.md) describes the one missing study for a stronger utility claim.
## Log
12-30-2026 18:28 CST -- Plan pushed before any new outcomes.
12-30-2026 18:29 CST -- Verified cache checksums, live gateway and reused connections. Slurm queue empty via controller. No new environment required.
12-30-2026 18:31 CST -- all eight workers launched in bsdc18_order on empty mercury2 devices 0–7. The first eight natural-order fits finished. One took 66.1 seconds with a 3,852 MiB peak. No tests run yet.
12-30-2026 18:35 CST -- 16/40 batches have all four vectors, covering 8,192 rows. The first four deterministic checks passed on a small hand-computed example and test arrays. Primary inference remains pending.
12-30-2026 18:38 CST -- 24/40 matched batches have finished across both sources. Five-epoch and frozen settings each have 48/80 vectors. All test decisions remain locked.
12-30-2026 18:41 CST -- 32/40 batches have finished. Both sources are represented. No partial-sample tests were run.
12-30-2026 18:44 CST -- Collected all 160 vectors, 1.70 device-hours, raw replay and 16 tests passed. Exit 0 and no worker processes on mercury2.
12-30-2026 18:49 CST -- Published the manuscript and response draft at 2d87bce and the initial report layout at 4f50f76.
12-30-2026 18:52 CST -- Stanford Claude returned PASS_WITH_FIXES, zero critical issues. Light QA, 1 model, 1 stage.
12-30-2026 18:57 CST -- Verified 36b9b86 on origin/main. All four findings addressed. Repository and cold ZIP tests each passed 16/16. All three PDFs and 273 archive entries passed the checks.
12-30-2026 18:58 CST -- Updated the companion Doc, completed the evidence record and confirmed the plan still matches 76254fb.
