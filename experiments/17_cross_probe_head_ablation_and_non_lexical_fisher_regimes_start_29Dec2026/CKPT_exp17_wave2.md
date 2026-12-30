# Checkpoint — Experiment 17 Wave 2 Derisking

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/CKPT_exp17_wave2.md>

- **Created:** `12-29-2026 19:26 CST`
- **Last updated:** `12-29-2026 20:32 CST`

## Goal
Execute pre-registered Experiment 17 (`experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`) testing cross-probe & untied token-embedding dominance (`H17-A1`, `H17-A2`), `0`-epoch frozen-probe vs. `5`-epoch head-adapted equivalence & runtime speedup (`H17-B1`, `H17-B2`), and non-lexical `BLOCKS_ONLY` curvature regimes under zero-XOR `GINC` grammars (`H17-C1`) and fixed `10,240`-document cross-domain batching (`H17-C2`), then harden TMLR `#10746` (`main.pdf`, `00_dmlr_beyond_scale.pdf`, `tmlr_10746_anonymous_supplementary.zip`, `openreview_revision_response.md`, `mega_tech_report.pdf`, Ranked `README.md`) and pass deterministic + `1 model, 1 stage` Light QA (`agy`).

## What ran
- Locked `PREREG.md`, `run_exp17_gpu.py`, and `analyze_and_plot_exp17.py` on `origin/main` at `3992185` (`forecasts_exist_at_freeze: false`), added `tests/test_exp17_cross_probe_and_regimes.py` (`10 passed, 1 skipped`), `build_anonymous_supplement.py`, and `0`-warning BibTeX cleanup (`ced4df5`), cached all `13` corpora (`10,240` docs each, `cache_sha256_manifest.json` pinned) on `/dfs/scratch0/brando9/bsdc_exp17_29Dec2026/cached_batches/`, and launched primary `tmux` supervisor `bsdc_exp17_m2` on `mercury2` (`GPU 9` active at `100%`; `GPUs 0..8` left untouched for sibling `compel_exp09`) plus atomic DFS `mkdir`-locked empty-GPU-only (`< 500 MiB`, `0` compute apps) helpers `bsdc_exp17_sk1`, `bsdc_exp17_sk2`, and `bsdc_exp17_sk3` (`3fc7143`).

## Results
`2 / 129` JSONs finalized (`Qwen2.5-0.5B` `uspto` $N=15$: `5`-epoch `full=0.06869`, `emb=73.71%` [`57.69%` XOR], `blocks=26.29%`, `blocks_only=0.01926`; `0`-epoch `full=0.07813`, `emb=78.16%`, `blocks_only=0.01856`); `skampere1` A100 `GPU 7` joined empty-GPU pool running `gpt2_untied__ub` while `mercury2` `GPU 9` runs `qwen25__pubmed`.

## Stuck / blocked
nothing (`mercury2` `GPUs 0..8` occupied by sibling `compel_exp09` ~80 min remaining; empty-GPU helpers armed across `skampere1..3`).

## Next steps
1. `[p 10/10]` Monitor `bsdc_exp17_m2` (`task-195`) + `bsdc_exp17_sk1..3` to `129/129` JSON completion, verify `0 MiB` GPU release across all hosts, and copy `runs/`, `exp17_summary.json`, CSVs, and plots into `experiments/17_.../`.
2. `[p 9/10]` Run `pytest -q tests/` (`11/11` passing), integrate verified Experiment 17 findings into TMLR `#10746` (`main.pdf`) + DMLR (`00_dmlr_beyond_scale.pdf`) + `openreview_revision_response.md` + `tmlr_10746_anonymous_supplementary.zip` + `mega_tech_report.pdf` + Ranked `README.md` + `HONEST_VENUE_AND_AWARD_ASSESSMENT_12-29-2026.md` + Companion Google Doc (`1xkrHND0Jw6Dhm1UG9X6zZlqwuYYkiQKDUgd9i9EI898`).
3. `[p 9/10]` Run `1 model, 1 stage` Light QA (`agy -p --dangerously-skip-permissions --model gemini-4-carbon-high`), apply verified fixes, push to `origin/main`, update `~/agent-sync`, and email `[RUN DONE]`.

## Brando to-do
none (until final revised TMLR `#10746` OpenReview upload).

## Log
- `12-29-2026 19:26 CST` -- Locked `PREREG.md`, `run_exp17_gpu.py`, `analyze_and_plot_exp17.py`, and live `results.md` prior to GPU launch (`3992185`).
- `12-29-2026 19:52 CST` -- Cached `13` corpora on DFS (`207.3s`), launched `bsdc_exp17_m2` (`mercury2` `GPU 9`) + empty-GPU helpers `bsdc_exp17_sk1..3` (`3fc7143`).
- `12-29-2026 20:32 CST` -- First `Qwen2.5-0.5B` (`uspto` `5`-ep & `0`-ep) JSONs completed (`2/129`); `skampere1` A100 `GPU 7` emptied and joined helper queue (`gpt2_untied__ub`).
