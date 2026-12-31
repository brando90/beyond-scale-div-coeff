# Wave 3 checkpoint — Experiment 18, 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/CKPT_exp18_wave3.md>

Created: 12-30-2026 18:29 CST
Last updated: 12-30-2026 18:29 CST

## Goal
Separate responses to order and domain with unigram-matched interventions for TMLR #10746. As of 12-30-2026 18:29 CST the plan is frozen.
## What ran
Read Wave 2 at 9718ef9 (129/129, no surviving process). Preregistered at 76254fb. Owner and notifier Codex (personal-codex / codexd). Stanford Claude then authorized Cursor fallback for one review. Stanford five-hour meter reported zero in an earlier snapshot, recheck at review. No billed calls.
## Results
None yet. Estimate 8 empty mercury2 RTX A4000 devices 0–7, five batches per device, about 4 GiB peak per device and 15–25 minutes using Experiment 17 timings. No inference server. Use memory-backed scratch because persistent disks have low free percentages. First 45 minutes end 19:09 CST. Reserve at least 30 minutes for publication.
## Stuck / blocked
Nothing.
## Next steps
1. Run bash experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/launch.sh with Experiment 17 cache parent, receipt directory and empty device IDs. Harvest all completed cells by 19:09 CST.
## Brando to-do
None for collection.
## Log
12-30-2026 18:28 CST -- Plan pushed before any new outcomes.
12-30-2026 18:29 CST -- Verified cache checksums, live gateway and reused connections. Slurm queue empty via controller. No new environment required.
