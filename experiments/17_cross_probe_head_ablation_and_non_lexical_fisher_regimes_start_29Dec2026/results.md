# Experiment 17: Cross-Probe & Weight-Tying Fisher Anatomy, 0-Epoch Frozen-Probe Ablation, and Non-Lexical Curvature Regimes

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/results.md>

- **Status:** `RUNNING` (started `12-29-2026 19:26 CST`; active GPU queue launched `12-29-2026 19:45 CST`)
- **Last updated:** `12-29-2026 21:55 CST`
- **Pre-registration:** Locked in [`PREREG.md`](PREREG.md) at [`3992185`](https://github.com/brando90/beyond-scale-div-coeff/commit/39921851bc30e1293a5a726354112dc0944c2560) (`forecasts_exist_at_freeze: false`) prior to launching GPU workers.
- **Active SNAP `tmux` sessions (strictly empty GPUs `< 500 MiB` + `0` compute apps only):** `12` active empty GPUs across `4` SNAP hosts — `bsdc_exp17_m2` on `mercury2` (`9` × RTX A4000 `GPUs 0,1,2,3,5,6,7,8,9`), `bsdc_exp17_sk1` on `skampere1` (`1` × A100-80GB), `bsdc_exp17_sk2` on `skampere2` (`1` × H200), and `bsdc_exp17_sk3` on `skampere3` (`1` × B200).

## Phase Table

| Phase | Scope | Status | Numbers Obtained So Far |
|---|---|---|---|
| **Phase 0** | Pre-registration (`PREREG.md`), runner (`run_exp17_gpu.py`), analyzer (`analyze_and_plot_exp17.py`), and `README.md` registration | `DONE` | `6` primary hypotheses (`H17-A1`..`H17-C2`), Holm–Bonferroni $\alpha = 0.05$; `$0.00` API spend |
| **Phase 1 (`Arm A`)** | Cross-probe & weight-tying layer anatomy (`gpt2`, `gpt2_untied`, `EleutherAI/pythia-160m`, `Qwen/Qwen2.5-0.5B` $\times$ `10` datasets, $N=15\times 512$) | `IN PROGRESS` | `28 / 80` Arm-A JSONs done (`32 / 129` total): (1) **`Qwen/Qwen2.5-0.5B` (`8/8` real corpora `5`-ep complete!)**: `embed_tokens` share mean **`79.05%`** (range `71.82%–83.83%`), confirming `>75%` dominance even with `348,032` block filters (`4.16×` GPT-2); (2) **`gpt2_untied` (`7/8` real corpora `5`-ep complete + `lb, ub`)**: `0` non-input-prefix active rows (`100.00%` input subset), `LB` `wte=0.00%`, `UB` `blocks_only=0.01192 < real`, and **untying `lm_head` from `wte` drops real-corpus `wte` share from `~95%` (`gpt2`) to mean `59.52%` (range `56.05%–68.58%`)**, proving weight-tied `lm_head` softmax gradients co-drive GPT-2's `95%` `wte` concentration; (3) `pythia160m` running across `skampere2`/`skampere3` |
| **Phase 2 (`Arm B`)** | `0`-epoch frozen-probe vs. `5`-epoch head-adapted `GPT-2` across all `11` real corpora ($N=20\times 512$) + `LB`/`UB` ($N=15\times 512$) | `IN PROGRESS` | `4` JSONs done (`uspto` `N=20` & `N=15` `5`-ep & `0`-ep complete; `pubmed` & `uspto_pubmed_mix` running on `mercury2`) |
| **Phase 3 (`Arm C`)** | Non-lexical Fisher regimes: `C1` zero-XOR `GINC` (`17` conditions, $N=15\times 128$) + `C2` fixed `10,240`-doc batching (`4` groupings, $N=20\times 512$) | `PENDING` | Queued next on `9`-GPU `mercury2` pool (`0 / 21` runs) |
| **Phase 4** | Statistical verification, manuscript integration (`TMLR #10746` & `DMLR`), anonymous supplement rebuild, `mega_tech_report.pdf`, and Light QA (`agy`) | `PENDING` | Pending Phases 1–3 |

**TLDR-end:** [beyond-scale-div-coeff: wave-2-derisking] `32/129` Experiment 17 JSONs finished across `12` empty SNAP GPUs (`Qwen2.5-0.5B` `8/8` real corpora `5`-ep mean `79.05%` vs `gpt2_untied` `7/8` real corpora mean `59.52%`).
