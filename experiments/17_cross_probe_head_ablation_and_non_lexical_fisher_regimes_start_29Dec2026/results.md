# Experiment 17: Cross-Probe & Weight-Tying Fisher Anatomy, 0-Epoch Frozen-Probe Ablation, and Non-Lexical Curvature Regimes

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/results.md>

- **Status:** `RUNNING` (started `12-29-2026 19:26 CST`; active GPU queue launched `12-29-2026 19:45 CST`)
- **Last updated:** `12-29-2026 21:15 CST`
- **Pre-registration:** Locked in [`PREREG.md`](PREREG.md) at [`3992185`](https://github.com/brando90/beyond-scale-div-coeff/commit/39921851bc30e1293a5a726354112dc0944c2560) (`forecasts_exist_at_freeze: false`) prior to launching GPU workers.
- **Active SNAP `tmux` sessions (strictly empty GPUs `< 500 MiB` + `0` compute apps only):** `4` active empty GPUs across `3` SNAP hosts — `bsdc_exp17_sk3` on `skampere3` (`2` × B200 `GPUs 0, 4` active), `bsdc_exp17_sk1` on `skampere1` (`1` × A100-80GB `GPU 7` active), and `bsdc_exp17_m2` on `mercury2` (`1` × RTX A4000 `GPU 9` active) + standby `bsdc_exp17_sk2` (`skampere2`).

## Phase Table

| Phase | Scope | Status | Numbers Obtained So Far |
|---|---|---|---|
| **Phase 0** | Pre-registration (`PREREG.md`), runner (`run_exp17_gpu.py`), analyzer (`analyze_and_plot_exp17.py`), and `README.md` registration | `DONE` | `6` primary hypotheses (`H17-A1`..`H17-C2`), Holm–Bonferroni $\alpha = 0.05$; `$0.00` API spend |
| **Phase 1 (`Arm A`)** | Cross-probe & weight-tying layer anatomy (`gpt2`, `gpt2_untied`, `EleutherAI/pythia-160m`, `Qwen/Qwen2.5-0.5B` $\times$ `10` datasets, $N=15\times 512$) | `IN PROGRESS` | `12 / 129` JSONs done: (1) **`gpt2_untied`** (`ub, lb, fineweb, openwebtext` `5`-ep & `0`-ep): `0` non-input-prefix active rows (`100.00%` input subset), `LB` `wte=0.00%`, `UB` `blocks_only=0.01192 < 0.01795/0.01864`, AND **untying `lm_head` from `wte` drops real-corpus `wte` share from `~96%` (`gpt2`) to `56.05%–60.76%`** (`fineweb` `59.18%` `5`-ep / `60.76%` `0`-ep; `openwebtext` `56.05%` `5`-ep), revealing that weight-tied `lm_head` output-softmax gradients drive much of standard GPT-2's `95%` `wte` dominance; (2) **`Qwen2.5-0.5B`**: `uspto` `73.71%` `5`-ep (`78.16%` `0`-ep), `pubmed` `79.82%` `5`-ep (`83.07%` `0`-ep) |
| **Phase 2 (`Arm B`)** | `0`-epoch frozen-probe vs. `5`-epoch head-adapted `GPT-2` across all `11` real corpora ($N=20\times 512$) + `LB`/`UB` ($N=15\times 512$) | `PENDING` | `0 / 26` runs |
| **Phase 3 (`Arm C`)** | Non-lexical Fisher regimes: `C1` zero-XOR `GINC` (`17` conditions, $N=15\times 128$) + `C2` fixed `10,240`-doc batching (`4` groupings, $N=20\times 512$) | `PENDING` | `0 / 21` runs |
| **Phase 4** | Statistical verification, manuscript integration (`TMLR #10746` & `DMLR`), anonymous supplement rebuild, `mega_tech_report.pdf`, and Light QA (`agy`) | `PENDING` | Pending Phases 1–3 |

**TLDR-end:** [beyond-scale-div-coeff: wave-2-derisking] Pre-registered Experiment 17 (`PREREG.md`, `run_exp17_gpu.py`, `analyze_and_plot_exp17.py`) before any GPU Fisher run; ready to launch across idle `mercury2` RTX A4000 GPUs (`$0.00` spend).
