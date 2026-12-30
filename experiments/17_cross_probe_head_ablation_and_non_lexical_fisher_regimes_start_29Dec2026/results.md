# Experiment 17: Cross-Probe & Weight-Tying Fisher Anatomy, 0-Epoch Frozen-Probe Ablation, and Non-Lexical Curvature Regimes

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/results.md>

- **Status:** `RUNNING` (started `12-29-2026 19:26 CST`; active GPU queue launched `12-29-2026 19:45 CST`)
- **Last updated:** `12-29-2026 22:21 CST`
- **Pre-registration:** Locked in [`PREREG.md`](PREREG.md) at [`3992185`](https://github.com/brando90/beyond-scale-div-coeff/commit/39921851bc30e1293a5a726354112dc0944c2560) (`forecasts_exist_at_freeze: false`) prior to launching GPU workers.
- **Active SNAP `tmux` sessions (strictly empty GPUs `< 500 MiB` + `0` compute apps only):** `bsdc_exp17_m2` on `mercury2` (`9` × RTX A4000 `GPUs 0,1,2,3,5,6,7,8,9`) + single-supervisor helpers `bsdc_exp17_sk1` (`skampere1`), `bsdc_exp17_sk2` (`skampere2`), and `bsdc_exp17_sk3` (`skampere3` `GPU 5` B200).

## Phase Table

| Phase | Scope | Status | Numbers Obtained So Far |
|---|---|---|---|
| **Phase 0** | Pre-registration (`PREREG.md`), runner (`run_exp17_gpu.py`), analyzer (`analyze_and_plot_exp17.py`), and `README.md` registration | `DONE` | `6` primary hypotheses (`H17-A1`..`H17-C2`), Holm–Bonferroni $\alpha = 0.05$; `$0.00` API spend |
| **Phase 1 (`Arm A`)** | Cross-probe & weight-tying layer anatomy (`gpt2`, `gpt2_untied`, `EleutherAI/pythia-160m`, `Qwen/Qwen2.5-0.5B` $\times$ `10` datasets, $N=15\times 512$) | `IN PROGRESS` | `50 / 80` Arm-A JSONs done (`58 / 129` total): (1) **`Qwen/Qwen2.5-0.5B` `20/20` COMPLETE**: `5`-ep real `embed_tokens` mean **`79.05%`** (`71.82%–83.83%`), `0`-ep mean **`82.56%`**, and `UB` `blocks_only = 0.01463 < min_real = 0.01661` (`pubmed`); (2) **`gpt2_untied` `18/20` done** (`uspto` finishing on `skampere3` B200): `7/8` real `5`-ep `wte` mean **`59.52%`** (`56.05%–68.58%`), `0` non-input-prefix rows, `UB` `blocks_only = 0.01192 < min_real = 0.01720`; (3) **`pythia160m` `6/20` done**: `fineweb` `emb_pct = 92.73%` (`0` non-input-prefix rows), while `UB` `blocks_only = 0.04748 > fineweb 0.01408` (falsifying universal 4-probe `UB` rejection `H17-A2` on `Pythia-160M`!) |
| **Phase 2 (`Arm B`)** | `0`-epoch frozen-probe vs. `5`-epoch head-adapted `GPT-2` across all `11` real corpora ($N=20\times 512$) + `LB`/`UB` ($N=15\times 512$) | `IN PROGRESS` | `4 / 11` real corpora done (`uspto, pubmed, uspto_pubmed_mix, wikitext103`); remaining `7` running simultaneously on `mercury2` `GPUs 0..5,8,9`; also verified Bartlett zero-mean Fisher scaling (`legacy_shift=False` median block $g^2 = 1.60\times 10^{-8}$ vs `legacy_shift=True` $2.95\times 10^{-7}$, `18.5×` shift) |
| **Phase 3 (`Arm C`)** | Non-lexical Fisher regimes: `C1` zero-XOR `GINC` (`17` conditions, $N=15\times 128$) + `C2` fixed `10,240`-doc batching (`4` groupings, $N=20\times 512$) | `PENDING` | Queued immediately behind `gpt2_n20` wave on `mercury2` (`0 / 21` runs) |
| **Phase 4** | Statistical verification, manuscript integration (`TMLR #10746` & `DMLR`), anonymous supplement rebuild, `mega_tech_report.pdf`, and Light QA (`agy`) | `PENDING` | Pending Phases 1–3 |

**TLDR-end:** [beyond-scale-div-coeff: wave-2-derisking] `58/129` Experiment 17 JSONs finished (`Qwen2.5-0.5B` `20/20` complete at `79.05%` mean `embed_tokens` share and `UB` `blocks_only = 0.01463 < 0.01661`; `Pythia-160M` `UB` `blocks_only = 0.04748` falsifies universal 4-probe `UB` rejection; Bartlett zero-mean Fisher scaling verified).
