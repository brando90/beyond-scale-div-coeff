# Checkpoint — Experiment 17 Wave 2 Derisking

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/CKPT_exp17_wave2.md>

- **Created:** `12-29-2026 19:26 CST`
- **Last updated:** `12-29-2026 19:26 CST`

## Goal
Execute pre-registered Experiment 17 (`experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`) testing cross-probe & untied token-embedding dominance (`H17-A1`, `H17-A2`), `0`-epoch frozen-probe vs. `5`-epoch head-adapted equivalence & runtime speedup (`H17-B1`, `H17-B2`), and non-lexical `BLOCKS_ONLY` curvature regimes under zero-XOR `GINC` grammars (`H17-C1`) and fixed `10,240`-document cross-domain batching (`H17-C2`), then harden TMLR `#10746` (`main.pdf`, `00_dmlr_beyond_scale.pdf`, `tmlr_10746_anonymous_supplementary.zip`, `openreview_revision_response.md`, `mega_tech_report.pdf`, Ranked `README.md`) and pass deterministic + `1 model, 1 stage` Light QA (`agy`).

## What ran
- Synced `~/agent-sync`, verified `origin/main` at `7b80a13`, ran `snap_health.sh` and `nvidia-smi` across `skampere1..3` and `mercury1..2` (`mercury2` GPUs `1..9` idle at `1 MiB`, `0%`; `GPU 0` occupied and left untouched; `/dfs/scratch0` `442 GiB` free), verified probe module partitions, and locked `PREREG.md`, `run_exp17_gpu.py`, and `analyze_and_plot_exp17.py`.

## Results
none yet (`forecasts_exist_at_freeze: false`).

## Stuck / blocked
nothing.

## Next steps
1. `[p 10/10]` Push pre-registration commit to `origin/main` before running any Experiment 17 GPU computation.
2. `[p 10/10]` Cache `13` deterministic `seed=42` corpora on `/dfs/scratch0/brando9/bsdc_exp17_29Dec2026/cached_batches/` and run `Arm A` + `Arm B` + `Arm C` across idle `mercury2` GPUs `1..8`, freeing all GPUs immediately on completion.
3. `[p 9/10]` Run locked `analyze_and_plot_exp17.py`, write unit tests `tests/test_exp17_cross_probe_and_regimes.py`, integrate into TMLR/DMLR/OpenReview/mega-report/`README.md`, sync Companion Google Doc, and run single-stage `agy` Light QA.

## Brando to-do
none (until final revised TMLR `#10746` OpenReview upload).

## Log
- `12-29-2026 19:26 CST` -- Locked `PREREG.md`, `run_exp17_gpu.py`, `analyze_and_plot_exp17.py`, and live `results.md` prior to GPU launch.
