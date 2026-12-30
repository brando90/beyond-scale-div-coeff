# Checkpoint — Experiment 17 Wave 2 Derisking

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/CKPT_exp17_wave2.md>

- **Created:** `12-29-2026 19:26 CST`
- **Last updated:** `12-29-2026 23:42 CST`

## Goal
Complete pre-registered Experiment 17 (`experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`), harden TMLR `#10746` (`main.pdf`, `00_dmlr_beyond_scale.pdf`, `tmlr_10746_anonymous_supplementary.zip`, `openreview_revision_response.md`, `email_to_ae_giannis_daras_draft.md`, `mega_tech_report.pdf`, Ranked `README.md`, `HONEST_VENUE_AND_AWARD_ASSESSMENT_12-29-2026.md`, Companion Google Doc `1xkrHND0Jw6Dhm1UG9X6zZlqwuYYkiQKDUgd9i9EI898`), run deterministic checks + `1 model, 1 stage` Light QA (`agy --model gemini-4-carbon-high`), push to `origin/main`, log to `~/agent-sync`, and email `[RUN DONE]`.

## What ran
- Completed all `129 / 129` pre-registered GPU Fisher run records on SNAP (`mercury2` + `skampere1..3` empty GPUs), verified `0` remaining processes across all `4` SNAP hosts, downloaded all `129` JSONs into `outputs/runs/`, ran `analyze_and_plot_exp17.py` producing `outputs/exp17_summary.json`, CSVs, and `plots/exp17_cross_probe_ablation_and_regimes.{png,pdf}`, rebuilt TMLR `#10746` `main.pdf` (`47` pp), DMLR `00_dmlr_beyond_scale.pdf` (`62` pp), `mega_tech_report.pdf` (`11` pp), and `tmlr_10746_anonymous_supplementary.zip` (`263` entries, `0` leaks), synced Companion Google Doc `1xkrHND0Jw6Dhm1UG9X6zZlqwuYYkiQKDUgd9i9EI898` (with embedded figure), executed `1 model, 1 stage` Light QA via `agy --model gemini-4-carbon-high` (`qa/QA_agy_carbon_high_12-29-2026.md`), resolved all `1C/2M/5m` QA findings, and verified `pytest -q tests/` (`11 passed`) both in-repo and from a cold `/tmp` extraction of `tmlr_10746_anonymous_supplementary.zip`.

## Results
- `2 / 6` pre-registered hypotheses `CONFIRMED` and `4 / 6` `NOT_CONFIRMED` under Holm–Bonferroni $\alpha = 0.05$:
  - `H17-A1` (`NOT_CONFIRMED`, $p_{\mathrm{Holm}} = 0.1221$): `gpt2` `95.17%`, `pythia160m` `91.04%`, `qwen25_0p5b` `79.05%`, vs `gpt2_untied` `57.99%` (`0`-ep `57.21%` vs tied `95.86%`), causally isolating weight-tied `lm_head` softmax gradient sharing + $f_{\mathrm{XOR,arch}}$ predicting `GPT-2 / Qwen2.5-0.5B` scale ratio within `1.8%` (`2.92×` vs `2.97×`).
  - `H17-A2` (`NOT_CONFIRMED`, $p_{\mathrm{Holm}} = 0.1221$): `BLOCKS_ONLY` places `UB < min_real` on `gpt2`, `gpt2_untied`, and `qwen25_0p5b`, but fails on `pythia160m` (`0.04748 > 0.01644`).
  - `H17-B1` (`CONFIRMED`, $p_{\mathrm{Holm}} = 2.00\times 10^{-4}$): `0`-epoch frozen vs `5`-epoch full Task2Vec on `11` real corpora gives $r = 0.9973, \rho = 0.9727, \tau = 0.9273$ at `6.95×` single-hardware RTX A4000 speedup (`211.71 s` vs `1,471.75 s`), whereas `H17-B2` (`NOT_CONFIRMED`, $p_{\mathrm{Holm}} = 0.2911$) shows `BLOCKS_ONLY` shifts ($\rho = 0.3545$).
  - `H17-C1` (`NOT_CONFIRMED`, $p_{\mathrm{Holm}} = 0.2911$): zero-XOR `GINC` has `99.51%–99.58%` block share and `0.0` input/Fisher XOR (`dup` flat, `disparity` $p = 2.90\times 10^{-5}$), with $K=10 - K=1 = +0.01345 [-0.00526, +0.03216]$ ($p = 0.1456$).
  - `H17-C2` (`CONFIRMED`, $p_{\mathrm{Holm}} = 6.50\times 10^{-5}$): fixed `10,240`-doc cross-domain `USPTO × PubMed` `BLOCKS_ONLY` (`0.04892`) is `2.72×` within-domain (`0.01797`, exact $\binom{20}{10}$ $p = 2 / 184{,}756 = 1.08\times 10^{-5}$).
  - Historical target-indexing reconciliation: `Exp 17` (`legacy_shift_mc_targets=False`) vs `Exp 11` Table 2 (`legacy_shift_mc_targets=True`, run pre-`3445f84`) correlates at $r = 0.9624, \rho = 0.9636$ across all `11` real corpora while Bartlett zero-mean cancellation reduces median block $g^2$ `18.5×`.

## Stuck / blocked
nothing.

## Next steps
1. `[p 10/10]` Brando uploads verified `paper_latex/TMLR_2026_BeyondScale/main.pdf` + `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/tmlr_10746_anonymous_supplementary.zip` and posts `openreview_revision_response.md` on OpenReview (`3ndFgcqAic`).
2. `[p 7/10]` Brando reviews and sends `email_to_ae_giannis_daras_draft.md` to Action Editor Giannis Daras after uploading.

## Brando to-do
Upload verified TMLR `#10746` `main.pdf` + `tmlr_10746_anonymous_supplementary.zip` and post `openreview_revision_response.md` on OpenReview (`3ndFgcqAic`).

## Log
- `12-29-2026 19:26 CST` -- Locked `PREREG.md`, `run_exp17_gpu.py`, `analyze_and_plot_exp17.py` (`3992185`).
- `12-29-2026 19:52 CST` -- Cached `13` corpora on DFS and launched `bsdc_exp17_m2` + helpers (`3fc7143`).
- `12-29-2026 21:55 CST` -- `32/129` JSONs completed; scaled across `12` empty GPUs (`66a1488`).
- `12-29-2026 22:21 CST` -- `58/129` JSONs completed; verified Bartlett `18.5×` block-gradient scaling (`2c6c3b4`).
- `12-29-2026 22:42 CST` -- `90/129` JSONs completed; fixed pure-NumPy `GINC` mode (`7de4270`, `d4df0fe`).
- `12-29-2026 23:10 CST` -- `129/129` JSONs completed (`0` SNAP procs remaining); `11/11` pytest passing; finalized `results.md`.
- `12-29-2026 23:16 CST` -- Integrated Exp 17 across TMLR (`47`p), DMLR (`62`p), `mega_tech_report.pdf` (`11`p), Ranked `README.md`, venue assessment, and Companion Google Doc (`926870d`).
- `12-29-2026 23:42 CST` -- Completed `1 model, 1 stage` `agy` (`gemini-4-carbon-high`) Light QA (`1C/2M/5m` -> all `8/8` fixed & deterministically re-verified, `11/11` cold-ZIP pytest passing, `0` leaks).
