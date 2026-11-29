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

---

## 4. November 29 Live Verbatim Forum Closure & Cross-Company Codex Audit (`gpt-6-astra`)

On `2026-11-29`, after human verification cleared the OpenReview challenge on [`https://openreview.net/forum?id=3ndFgcqAic`](https://openreview.net/forum?id=3ndFgcqAic), read-only browser inspection retrieved the complete verbatim text of all `7 / 7` notes (`3` reviews: `buGzhNJXAr` [Scgf], `V1yRAiQIWB` [816e], `FKCUQb25mD` [4H4L]; `4` November 11 rebuttals: `UXe6hYu8KI`, `pZtRFcTM2M`, `4rIQOqAGh4`, `dE803L1orI`; `0` replies after Nov 11).

### Additional Verbatim Commitments Closed (`QA_BASE = 51d9205`)

1. **Probe-, objective-, tokenizer-, adaptation-, & batching-conditioned framing:** Updated Abstract (`main.tex:75`, `00_dmlr_beyond_scale.tex:64`), Introduction (`01_introduction.tex:21, 32`), Method opening (`02_method.tex:12`), Discussion (`05_discussion.tex:10`), Appendix C.3 (`99_appendix.tex`), and Appendix M (`99_appendix.tex:896`, replacing rejection of model dependence with an explicit methodological limitation).
2. **Expanded Broader Impact Statement:** Updated both `main.tex:96` and `00_dmlr_beyond_scale.tex:94` (`p. 18` in TMLR) to warn that maximizing diversity alone can reward noisy, low-quality, harmful, private, or copyrighted material, that English GPT-2 probe/tokenizer biases favor certain varieties/structures, and that separate privacy, provenance, safety, and task-utility checks are required.
3. **`Table 1` & `Figure 12` Invalid Pair-Level Margins Withdrawn:** Removed all legacy $\pm$ pair-level intervals from `Table 1` (`02_method.tex:162–199`), noted non-monotonic mixture example `C4+WikiText-103 Mix1` (`0.235 < 0.2374` C4 alone), and marked `Figure 12` historical error bars invalid for inference (`99_appendix.tex:641`).
4. **3-Scheme Sampling Taxonomy:** Explicitly distinguished interleaved multi-source mixtures, single-component concatenated cross-diversity batches, and equal-source pre-training mixtures (`02_method.tex:74`, `99_appendix.tex:694–720`).
5. **Sub-Convergent GPT-2 vs. Exploratory `7B` Scope:** Separated `8` principal small GPT-2 configurations (`51M`–`1.5B`, `4.82`–`7.28` nats, explicitly noting no convergence or initialization-matched/in-domain learning-curve checks) from `7` exploratory, extremely token-limited LLaMA-2 `7B` configurations (`Abstract`, `Intro`, `Section 3.1`, `Section 5`, `Table 8` caption).
6. **GPT-4o Proxy-Annotation Framing & Honest Provenance Boundary:** Renamed `Section 3.6` (`03_experiments.tex:149`), stated proxy scope vs. human validation, and honestly disclosed that the script's hard-coded reference scores (`0.208, 0.207, 0.199, 0.160`) lack archived computation logs (`Section 3.6:152–155`).
7. **Evaluation Alignment Limitation (`Section 3.7`):** Explicitly stated that frequency-weighted Jaccard checks only unigram frequencies and does not rule out higher-order sequence, syntactic, stylistic, or semantic alignment (`03_experiments.tex:171`).
8. **4-Stage RTX A4000 Timings & Representation Integration (`Section 3.8`):** Reported verified `seed42` 11-corpus medians (`2.0 s` tokenize, `1,219.6 s` 5-epoch head adaptation, `286.5 s` Fisher, `0.08 s` aggregation; total median `1,511.0 s`, `3.84 GB` peak VRAM) alongside Appendix C.1/G (`r=0.486`) and DSIR positioning without superiority claims (`03_experiments.tex:219–223`).
9. **Table 4 Bolding Consistency:** Bolded `\textbf{4.537}` for `51M (557M) USPTO` STEM (`03_experiments.tex:324`).
10. **Anonymized Supplementary Archive (`tmlr_10746_anonymous_supplementary.zip`):** Built `169,490`-byte (`165.5 KiB`, `69` files: `code/`, `scripts/`, `analysis/`, `audit_outputs/`, `outputs/`) strictly anonymized archive verified against all identity/path/syntax checks without altering `src/diversity/`.

### Cross-Company Codex Audit (`codex exec -m gpt-6-astra`) — Findings & Resolution

- **CLI Fallback Trail:** `agy --model claude-opus-5-5-high` hit `RESOURCE_EXHAUSTED` (third-party quota reset in 29h), so independent cross-company QA was executed on OpenAI `codex exec -m gpt-6-astra` (quota reset Nov 29 10:33 AM).
- **Fixes Applied by Codex:**
  1. Scrubbed residual personal ChatGPT/Claude/Colab links, cluster-path residue, and author initials inside `tmlr_10746_anonymous_supplementary.zip`, repaired invalid anonymized Python identifier in `code/div_coeff.py:265`, and confirmed all `69` archived files, `49` JSONs, and `16` Python files parse cleanly.
  2. Caught and removed an unsupported `$100\times 128$` provenance claim for the `0.208/0.207/0.199/0.160` GPT-4o reference constants in `03_experiments.tex:153`, replacing it with the exact evidentiary boundary (`pZtRFcTM2M` compliance: do not guess provenance without computation records).
  3. Corrected Broader Impact page (`p. 18`), `Figure 13` appendix (`Appendix K`), `configurations` vs. `runs` wording, and clarified separate timing medians need not sum to total median.
  4. Resolved `10` narrow-column DMLR overfull boxes, reflowed `math_commands.tex` for `latex_sentence_lines.py --check` (`PASS` across all files in both roots), and rebuilt both PDFs cleanly (`TMLR`: `42` pages, `0` errors/undef refs/overfull boxes; `DMLR`: `55` pages, `0` errors/undef refs/overfull boxes).
- **Final Open Finding Accounted Honestly:** Codex recorded `CRITICAL: 0, MAJOR: 1, VERDICT: NEEDS_REVISION` specifically because historical computation logs generating the hardcoded `0.208/0.207/0.199/0.160` GPT-4o constants could not be recovered (`03_experiments.tex:153` discloses this transparently rather than fabricating provenance). Stale `"HTTP 403"` disclaimer in `openreview_revision_response.md:29` was updated to reflect direct browser retrieval of all verbatim forum posts.
