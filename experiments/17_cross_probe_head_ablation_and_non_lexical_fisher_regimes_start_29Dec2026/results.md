# Experiment 17: Cross-Probe & Weight-Tying Fisher Anatomy, 0-Epoch Frozen-Probe Ablation, and Non-Lexical Curvature Regimes

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/results.md>

- **Status:** `RUNNING` (started `12-29-2026 19:26 CST`; active GPU queue launched `12-29-2026 19:45 CST`)
- **Last updated:** `12-29-2026 20:32 CST`
- **Pre-registration:** Locked in [`PREREG.md`](PREREG.md) at [`3992185`](https://github.com/brando90/beyond-scale-div-coeff/commit/39921851bc30e1293a5a726354112dc0944c2560) (`forecasts_exist_at_freeze: false`) prior to launching GPU workers.
- **Active SNAP `tmux` sessions (strictly empty GPUs `< 500 MiB` + `0` compute apps only):** `bsdc_exp17_m2` on `mercury2` (`GPU 9` finished `qwen25__uspto` and running `qwen25__pubmed`; `GPUs 0..8` ~40 min from freeing after sibling `compel_exp09`) plus `bsdc_exp17_sk1` on `skampere1` (`A100-SXM4-80GB GPU 7` active at `98%` running reverse-queue `gpt2_untied__*` -> `pythia160m__*`), and standby empty-GPU helpers `bsdc_exp17_sk2` (`skampere2`) and `bsdc_exp17_sk3` (`skampere3`).

## Phase Table

| Phase | Scope | Status | Numbers Obtained So Far |
|---|---|---|---|
| **Phase 0** | Pre-registration (`PREREG.md`), runner (`run_exp17_gpu.py`), analyzer (`analyze_and_plot_exp17.py`), and `README.md` registration | `DONE` | `6` primary hypotheses (`H17-A1`..`H17-C2`), Holm–Bonferroni $\alpha = 0.05$; `$0.00` API spend |
| **Phase 1 (`Arm A`)** | Cross-probe & weight-tying layer anatomy (`gpt2`, `gpt2_untied`, `EleutherAI/pythia-160m`, `Qwen/Qwen2.5-0.5B` $\times$ `10` datasets, $N=15\times 512$) | `IN PROGRESS` | `2 / 80` runs done (`Qwen2.5-0.5B` `uspto`: `5`-ep `full=0.06869`, `emb=73.71%` [`57.69%` XOR], `blocks=26.29%`, `blocks_only=0.01926`; `0`-ep `full=0.07813`, `emb=78.16%`, `blocks_only=0.01856`); `qwen25__pubmed` + `gpt2_untied__ub` active |
| **Phase 2 (`Arm B`)** | `0`-epoch frozen-probe vs. `5`-epoch head-adapted `GPT-2` across all `11` real corpora ($N=20\times 512$) + `LB`/`UB` ($N=15\times 512$) | `PENDING` | `0 / 26` runs |
| **Phase 3 (`Arm C`)** | Non-lexical Fisher regimes: `C1` zero-XOR `GINC` (`17` conditions, $N=15\times 128$) + `C2` fixed `10,240`-doc batching (`4` groupings, $N=20\times 512$) | `PENDING` | `0 / 21` runs |
| **Phase 4** | Statistical verification, manuscript integration (`TMLR #10746` & `DMLR`), anonymous supplement rebuild, `mega_tech_report.pdf`, and Light QA (`agy`) | `PENDING` | Pending Phases 1–3 |

**TLDR-end:** [beyond-scale-div-coeff: wave-2-derisking] Pre-registered Experiment 17 (`PREREG.md`, `run_exp17_gpu.py`, `analyze_and_plot_exp17.py`) before any GPU Fisher run; ready to launch across idle `mercury2` RTX A4000 GPUs (`$0.00` spend).
