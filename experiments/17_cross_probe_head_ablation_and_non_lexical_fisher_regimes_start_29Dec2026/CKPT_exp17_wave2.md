# Checkpoint — Experiment 17 Wave 2 Derisking

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/CKPT_exp17_wave2.md>

- **Created:** `12-29-2026 19:26 CST`
- **Last updated:** `12-29-2026 22:42 CST`

## Goal
Execute pre-registered Experiment 17 (`experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`) testing cross-probe & untied token-embedding dominance (`H17-A1`, `H17-A2`), `0`-epoch frozen-probe vs. `5`-epoch head-adapted equivalence & runtime speedup (`H17-B1`, `H17-B2`), and non-lexical `BLOCKS_ONLY` curvature regimes under zero-XOR `GINC` grammars (`H17-C1`) and fixed `10,240`-document cross-domain batching (`H17-C2`), then harden TMLR `#10746` (`main.pdf`, `00_dmlr_beyond_scale.pdf`, `tmlr_10746_anonymous_supplementary.zip`, `openreview_revision_response.md`, `mega_tech_report.pdf`, Ranked `README.md`) and pass deterministic + `1 model, 1 stage` Light QA (`agy`).

## What ran
- Locked `PREREG.md`, `run_exp17_gpu.py`, and `analyze_and_plot_exp17.py` on `origin/main` at `3992185` (`forecasts_exist_at_freeze: false`), added `tests/test_exp17_cross_probe_and_regimes.py` (`10 passed, 1 skipped`), `build_anonymous_supplement.py`, and `0`-warning BibTeX cleanup (`ced4df5`), cached all `13` corpora (`10,240` docs each, `cache_sha256_manifest.json` pinned) on `/dfs/scratch0/brando9/bsdc_exp17_29Dec2026/cached_batches/`, and launched primary `tmux` supervisor `bsdc_exp17_m2` on `mercury2` (`GPU 9` active at `100%`; `GPUs 0..8` left untouched for sibling `compel_exp09`) plus atomic DFS `mkdir`-locked empty-GPU-only (`< 500 MiB`, `0` compute apps) helpers `bsdc_exp17_sk1`, `bsdc_exp17_sk2`, and `bsdc_exp17_sk3` (`3fc7143`).

## Results
`90 / 129` JSONs finalized: (1) `Arm B` `11/11` real corpora on single-hardware `mercury2` RTX A4000 COMPLETE: `0`-epoch frozen vs `5`-epoch full Task2Vec gives **$r = 0.9973, \rho = 0.9727, \tau = 0.9273$ at `6.95×` wall-clock speedup (`211.71 s` vs `1,471.75 s` median)** (`H17-B1` `CONFIRMED` track), whereas `BLOCKS_ONLY` `0`-ep vs `5`-ep drops to **$\rho = 0.3545$ ($r = 0.6005$)** (`H17-B2` `NOT_CONFIRMED`), proving `5`-epoch adaptation is redundant for `wte`-dominated full Task2Vec rankings yet materially reshapes non-embedding `BLOCKS_ONLY` curvature; (2) `2×2` GPT-2 `{tied, untied} × {5-ep, 0-ep}` COMPLETE across all `8/8` real corpora (`95.17% / 95.86%` tied vs `57.99% / 57.21%` untied); (3) `Qwen2.5-0.5B` `20/20` COMPLETE (`79.05%` `5`-ep, `82.56%` `0`-ep); (4) `GINC` `sentence_transformers` import fixed (`7de4270`) and `4` empty-GPU shards armed in `bsdc_exp17_m2:ginc_shards`.

## Stuck / blocked
nothing (`12` empty GPUs actively draining the remaining jobs; deduplicated all helper `tmux` supervisor windows to `1` per host and cleaned stale DFS claims).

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
- `12-29-2026 21:15 CST` -- `12/129` JSONs completed (`gpt2_untied` reveals `56.05%–60.76%` `wte` share vs `~96%` tied `gpt2` and `0` non-input-prefix rows); `2` × B200 (`skampere3` `GPUs 0, 4`) joined empty-GPU pool (`e332400`).
- `12-29-2026 21:55 CST` -- `32/129` JSONs completed (`Qwen2.5-0.5B` `8/8` real corpora `5`-ep mean `79.05%`; `gpt2_untied` `7/8` real corpora `5`-ep mean `59.52%`); scaled out to `9` empty RTX A4000 GPUs on `mercury2` plus `3` single-supervisor `skampere1..3` helpers (`12` empty GPUs total).
- `12-29-2026 22:21 CST` -- `58/129` JSONs completed (`Qwen2.5-0.5B` `20/20` complete; `Pythia-160M` `UB` `blocks_only = 0.04748` falsifies `H17-A2`; Bartlett zero-mean Fisher scaling `18.5×` shift verified for `legacy_shift_mc_targets=False` vs `True`).
- `12-29-2026 22:42 CST` -- `90/129` JSONs completed (`Arm B` `11/11` real corpora complete: `0`-ep vs `5`-ep full Task2Vec $r=0.9973, \rho=0.9727$ at `6.95×` speedup vs `BLOCKS_ONLY` $\rho=0.3545$; `gpt2_untied` `20/20` complete at `57.99%` `5`-ep / `57.21%` `0`-ep; fixed `GINC` pure-NumPy import `7de4270` and launched `4`-shard empty-GPU `ginc_shards`).
