# Checkpoint: Beyond Scale Derisking, Exp 16 Anatomy, TMLR #10746 Hardening & Ranked README (`12-28-2026`)

- **Date:** `12-28-2026`
- **Status:** `COMPLETE` (pushed to `origin/main`, dual-family QA verified and all verified findings resolved)
- **Owner:** Antigravity (`Gemini`)
- **Repo:** `brando90/beyond-scale-div-coeff` (`main`, base commit `4cc35ae`)
- **Spend:** `$0.00` paid API spend (pure-CPU forensic analysis on SNAP existing artifacts + local LaTeX/pytest + included-plan dual-family QA via `agy` `gemini-4-carbon-high` and `codex` `gpt-6.3-astra xhigh`)
- **Cluster check (`12-28-2026 16:20 CST`):** `mercury2` (10/10 GPUs occupied), `skampere2` (8/8 H200 occupied), `skampere3` (8/8 B200 occupied) — zero sibling jobs disturbed; reused active ControlMaster SSH sockets (zero new gateway connections per Rule 38).
- **Companion Google Doc (Rule 92):** <https://docs.google.com/document/d/1xkrHND0Jw6Dhm1UG9X6zZlqwuYYkiQKDUgd9i9EI898/edit> (shared writer with all 4 Brando accounts).

## Completed Milestones
1. **Exp 16 (`experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/`):** Exact additive decomposition across `51` GPT-2 Fisher analyses (`48` unique `.npy` files, `max_identity_err = 9.16e-16`), full-pool `SVD-100` partial correlation diagnostics (`N = 89,468` USPTO / `204,232` PubMed), offline replay script & 3-panel figure (`plots/exp16_wte_dominance_and_exp15_inversion.{png,pdf}`), `results.md`, and `tests/test_exp16_wte_anatomy.py` (`8/8` pytest passing).
2. **TMLR `#10746` & DMLR Manuscript Hardening:** Reconciled Exps 13–16 in `02_method.tex` (`legacy_shift_mc_targets`), `03_experiments.tex` (`Section 3.13`, `Figure 9`), `05_discussion.tex`, `99_appendix.tex` (`Appendices C.2 & M`), and `openreview_revision_response.md`; mirrored byte-identically to DMLR; rebuilt TMLR `main.pdf` (`45` pp, `0` errors/undef/overfull/leaks), DMLR `00_dmlr_beyond_scale.pdf` (`59` pp), `paper_latex/mega_tech_report/mega_tech_report.pdf` (`9` pp, Exps 11–16), and `tmlr_10746_anonymous_supplementary.zip` (`119` entries, `0` identity leaks).
3. **Ranked `README.md` Guide & Honest Venue/Award Assessment:** Added sorted 17-row Ranked Experiment-Impact Guide (`21` folders + `1` integrity report, `28/28` local links verified) to `README.md` and `docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-28-2026.md` reconciled with dual-family SAC QA (`TMLR #10746`: `7.0–7.5/10` post-fix Accept; `ICML 2027`: `3.0–4.0/10` Reject; `Award`: `1.0–1.5/10` No).
4. **Dual-Family Independent QA:** Completed fresh-context read-only audits by `agy` (`gemini-4-carbon-high`: `0C/2M/10m`) and `codex` (`gpt-6.3-astra xhigh`, `personal-codex`: `1C/11M/12m`); resolved ALL verified critical, major, and minor issues and deterministically re-verified (`8/8` pytest, `0` LaTeX warnings/leaks, `0` zip leaks, `git diff --check` clean).
