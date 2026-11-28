# TMLR #10746 Rebuttal Compliance & 3-Stage Mega QA Report (`mega qa carbon high orch`)

**Date:** `2026-11-28`  
**QA Baseline (`QA_BASE`):** `8f4396b` (`origin/main`)  
**Owned Paths:** `paper_latex/TMLR_2026_BeyondScale`, `paper_latex/DMLR_2026_BeyondScale`, `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md`, `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/email_to_ae_giannis_daras_draft.md`

---

## 1. Fallback & Tooling Trail

- **OpenAI Codex CLI (`codex`):** Probed earlier — default profile hit ChatGPT usage limit until `Nov 29th, 2026 10:33 AM`; `CODEX_HOME=~/.codex-su` returned `401 Unauthorized`.
- **Standalone Claude Code CLI (`claude`):** Probed earlier — all profiles (`~/.claude`, `~/.claude-su`, `~/.claude-server-commander`) logged out (`"loggedIn": false`).
- **Cursor Agent CLI (`cursor-agent`):** Probed earlier — `Authentication required`.
- **OpenReview Direct Access:** `api2.openreview.net` / `api.openreview.net` returned HTTP `403`; interactive browser access hit OpenReview `/challenge` (`BLOCKED / BOT_CHECK_HIT`) and was stopped without attempting bypass. Compliance audit therefore cross-checks all commitments summarized from the November 11 rebuttals (`UXe6hYu8KI`, `pZtRFcTM2M`, `4rIQOqAGh4`, `dE803L1orI`) on forum `3ndFgcqAic`.
- **Cross-Company Subscription Reviewer CLI Used:** `/Users/brandomiranda/.local/bin/agy` (Antigravity subscription, zero API keys):
  - Stages 1 & 3 (Anthropic flagship): `claude-opus-5-5-high`
  - Stage 2 (Google Carbon Orchestrator): `gemini-pro-orchestrator` (invoked without `--effort`)

---

## 2. Three-Stage Sequential Mega QA Results

| Stage | Reviewer Role & Model | Command | Verdict | Findings & Resolution |
|---|---|---|---|---|
| **Stage 1** | Independent Cross-Company Reviewer #1 (`agy --model claude-opus-5-5-high`) | `agy --model claude-opus-5-5-high --dangerously-skip-permissions -p ...` | **`PASS`** (`CRITICAL: 0`, `MAJOR: 0`) | Verified every cell of `Table 7` (`tab:run_census`) vs. `hf_27_checkpoint_census.csv`, `Table 4` (`tab:mmlu_slices`), `Table 8–9` (`tab:div_vs_ce_val`/`cont`), `Table 10`, `main.aux` refs, TMLR/DMLR SHA-256 parity, sentence-per-line, anonymity, and dual PDFs. Noted 4 minor style/out-of-scope observations. |
| **Stage 2** | User-Requested Carbon Orchestrator (`agy --model gemini-pro-orchestrator`) | `agy --model gemini-pro-orchestrator --dangerously-skip-permissions -p ...` | **`FIXED`** (`CRITICAL: 0`, `MAJOR: 2`) | Caught & fixed 2 major pre-existing manuscript inaccuracies: (1) `03_experiments.tex:22` OpenWebText2 strict ordering count (`10 of 15` -> `9 of 15 strictly ordered`, Mix lowest in `10 of 15`, `14 of 15` negative slopes, single `+0.11` positive slope belongs to `GPT2-51M-328M`, not `LLaMA2-7B Run 3`); (2) `99_appendix.tex:932` inverted CE polarity (`increases cross-diversity and held-out web cross-entropy` -> `is generally associated with lower held-out web cross-entropy`). Also replaced internal `"Experiment 11"` phrasing at `openreview_revision_response.md:40` with `(Tables 2–3)`, mirrored `.tex` fixes to DMLR, and rebuilt both PDFs. |
| **Stage 3** | Clean-Eyes Independent Cross-Company Reviewer #2 (fresh `agy --model claude-opus-5-5-high`) | `agy --model claude-opus-5-5-high --dangerously-skip-permissions -p ...` | **`PASS`** (`CRITICAL: 0`, `MAJOR: 0`) | Independently refitted all 15 OWT2 & C4 slopes/orderings/$R^2$ (`0.734/0.917` GPT-2, `0.662/0.864` overall), re-verified `Table 7`, `Table 4`, `Table 10`, all `main.aux` numbers in both response/email drafts, SHA-256 parity, sentence-per-line, fresh dual PDFs (`TMLR` 41p / `DMLR` 54p, 0 errors/undef refs/overfull), and double-blind anonymity. |

---

## 3. Full TMLR #10746 Rebuttal Compliance Matrix

| Rebuttal Commitment / Reviewer Concern | Manuscript & Artifact Evidence (Verified Post-Stage-2) | Status |
|---|---|---|
| **Matched SBERT/BGE Vendi & RKE + Distinct-1..4 + LDA baselines on same texts (`Scgf`, `4H4L`)** | `Section 3.8`, `Table 2`, `Figure 5` (`03_experiments.tex`) | **Verified** |
| **Same-text batch-grouping control & uniform-shuffle protocol (`816e`)** | `Section 2.2`, `Section 3.9`, `Figure 6` (`02_method.tex`, `03_experiments.tex`) | **Verified** |
| **Valid batch-level U-statistic jackknife/bootstrap 95% CIs + 3-seed variance decomposition (`Scgf`)** | `Section 2.2`, `Algorithm 1`, `Section 3.8` (`02_method.tex`, `03_experiments.tex`) | **Verified** |
| **GINC duplicated-concept falsification + variety/disparity/balance sweeps (`4H4L`)** | `Section 3.10`, `Figure 7` (`03_experiments.tex`) | **Verified** |
| **Cross-probe robustness (GPT-2, Pythia-160M, Qwen2.5-0.5B) & LM-head init (`Scgf`, `816e`)** | `Section 2.1` (`02_method.tex:30`), `Section 3.11`, `Table 3`, `Figure 8` | **Verified** |
| **Domain-stratified MMLU validation + SHA-256 checkpoint forensics (`816e`)** | `Section 3.12`, `Table 4` (`03_experiments.tex`) | **Verified** |
| **Dedicated Run & Checkpoint Census Table (`Scgf`, `816e`)** | `Table 7` (`99_appendix.tex`), cross-linked from `Section 1` footnote, `Section 3.1`, `Section 3.12`, `Tables 8–10` | **Verified** |
| **Rename synthetic bounds to conceptual reference points (`Scgf`)** | `Table 1`, `Section 2.4`, `Section 3.8`, `Section 5`, `Appendix C.4`, `Appendix M` | **Verified** |
| **Drop causal/downstream wording; report null downstream accuracy honestly (`Scgf`, `816e`)** | Abstract, `Section 3.1`, `Section 3.7`, `Section 5`, `Appendix H.3` (`Table 10`), `Appendix M` | **Verified** |
| **Consistent `5` head-adaptation epochs & GPT-4o agreement (`26/30 = 86.7%`) (`Scgf`)** | `Section 2.1`, `Algorithm 1`, `Appendix J`, `Section 3.6` (`0` stale `10 epochs` hits) | **Verified** |
| **Move matched baselines into main text (`Scgf`)** | `Table 2` & `Figure 5` in `Section 3.8` | **Verified** |
| **Epiplexity + EmbDivBench (Su et al.) + Stirling diversity literature (`816e`, `4H4L`)** | `Section 4` (`04_related_work.tex`), `Appendix B` (`99_appendix.tex`), `dmlr_bib_refs.bib` | **Verified** |
| **Scope limit instead of 10B–50B pre-training run (`816e`)** | `Section 5` (`05_discussion.tex:11-12`) | **Verified** |
| **Single follow-up OpenReview comment + unsent AE email draft** | `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md`, `email_to_ae_giannis_daras_draft.md` | **Verified** |
