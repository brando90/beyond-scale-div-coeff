# Mega QA Report: Experiment 12 & Related Work Update (`11-28-2026`)

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/12_epiplexity_and_diversity_lit_review_start_28Nov2026/mega_qa_report.md>
**As of:** `11-28-2026`
**TLDR:** Completed the explicitly requested 3-stage sequential Mega QA chain (`Stage 1: Anthropic claude-opus-5-5-high` -> `Stage 2: Google gemini-pro-orchestrator [Carbon Orchestrator]` -> `Stage 3: fresh Anthropic claude-opus-5-5-high`) from base `3445f84`. Across the 3 stages, 6 major issues and 15 minor/structural issues were identified and resolved, leaving TMLR and DMLR sources byte-identical and both PDFs compiling cleanly with 0 undefined references/citations and 0 overfull boxes in TMLR.

---

## 1. Review Scope & Provider Fallback Record

- **Base commit (`QA_BASE`):** `3445f84`
- **Owned paths (`QA_PATHS`):**
  - `experiments/12_epiplexity_and_diversity_lit_review_start_28Nov2026/`
  - `paper_latex/TMLR_2026_BeyondScale/`
  - `paper_latex/DMLR_2026_BeyondScale/`
  - `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md`
- **Builder:** Antigravity (`agy` Google execution session)
- **Classification:** Critical / substantive scientific claims and pre-submission manuscript updates (requires strongest-tier cross-company acceptance coverage per `~/agents-config/workflows/qa-correctness.md`).
- **Provider Availability & Fallback Log:**
  - OpenAI `codex` (default `~/.codex`, `gpt-6-astra` / `ultra`): failed with ChatGPT usage limit (`try again at Nov 29th, 2026 10:33 AM`).
  - OpenAI `codex` (`~/.codex-su`): failed with `401 Unauthorized`.
  - Standalone `claude` profiles (`~/.claude`, `~/.claude-su`, `~/.claude-server-commander`): all three had `loggedIn: false` / expired auth.
  - `cursor-agent`: returned `Authentication required`.
  - **Resolved Cross-Company Flagship Dispatch (`agy`):** Used Antigravity subscription (`agy`) with **Anthropic `claude-opus-5-5-high`** (Stages 1 and 3, fresh contexts) alongside **Google `gemini-pro-orchestrator`** (Carbon Orchestrator, explicitly requested by user, Stage 2). OpenAI `gpt-6-astra` remained quota-blocked until Nov 29, 2026.

---

## 2. Three-Stage Sequential Mega QA Results

| Stage | Client / Model (Requested = Actual) | Company / Role | Verdict Block | Key Findings Resolved |
|---|---|---|---|---|
| **Stage 1** | `agy` / `claude-opus-5-5-high` | Anthropic / Acceptance (Independent Reviewer #1) | `VERDICT: FIXED` · `CRITICAL_ISSUES: 0` · `MAJOR_ISSUES: 4` · `FIXES_APPLIED: 8` · `STRUCTURAL: IMPROVED` | Separated `FineWeb2`/`WRAP`/`BeyondWeb` from synthetic collapse degradation claim (`04_related_work.tex`); softened ADO claim to "exhibits higher measured epiplexity" (`04_related_work.tex`, `99_appendix.tex`, `epiplexity_summary.md`); corrected `zhang2024harnessing` method name to `Quad`; replaced invented "macro-to-micro entropy" with `macro- to microscopic diversity-control strategies`; fixed `results.md` repo URL (`brando90/`); fixed grammar & anisotropy hedge in `99_appendix.tex`; mirrored to DMLR and rebuilt both PDFs. |
| **Stage 2** | `agy` / `gemini-pro-orchestrator` (Carbon Orchestrator) | Google / Self-Review & User-Requested Orchestrator | `VERDICT: FIXED` · `CRITICAL_ISSUES: 0` · `MAJOR_ISSUES: 1` · `FIXES_APPLIED: 4` · `STRUCTURAL: IMPROVED` | Corrected Figure 8b modality ordering in `epiplexity_summary.md` against `arXiv:2601.03220v2` Section 6.3 & Appendix C.9 Table 1 (`language > VQ-tokenized images > VQ-tokenized video > raw pixel images`); replaced banned LLM-ism `"envelope"` with `"budget"`; aligned inner `{...}` casing braces on `{SoftDedup}`, `{D2 Pruning}`, `{FineWeb2}`, `{BeyondWeb}` in `new_refs_supplement.bib`; cleaned 6 untracked DMLR auxiliary build files. |
| **Stage 3** | `agy` / `claude-opus-5-5-high` (fresh context) | Anthropic / Clean-Eyes Acceptance (Independent Reviewer #2) | `VERDICT: FIXED` · `CRITICAL_ISSUES: 0` · `MAJOR_ISSUES: 1` · `FIXES_APPLIED: 9` · `STRUCTURAL: IMPROVED` | Rewrote $\mathcal{V}$-information descriptions in `04_related_work.tex` & `99_appendix.tex` to accurately state inference-time constraint via predictive entropies rather than extractable model bits; restored `"when data order or selection changes"` qualifier in `04_related_work.tex`; fixed `"orthogonal"` -> `"complementary"`, logical-depth runtime characterization, Rule 30 persistent loss gap phrasing, and math-pipe / LaTeX escape issues in `epiplexity_summary.md`; wrapped 3 pre-existing overflowing tables in `03_experiments.tex` so TMLR compiles with 0 overfull boxes; mirrored to DMLR, rebuilt both PDFs, and cleaned DMLR build aux files. |

---

## 3. Final Post-Stage-3 Deterministic Verification

Verified deterministically after Stage 3's final edit:
- **TMLR vs. DMLR Shared-File Parity:** SHA-256 byte-for-byte identical across `03_experiments.tex`, `04_related_work.tex`, `99_appendix.tex`, and `dmlr_bib_refs.bib`.
- **LaTeX Sentence-Per-Line Lint (`latex_sentence_lines.py --check`):** Passed (`exit 0`) on all modified `.tex` files in both TMLR and DMLR.
- **Citation & Build Checks:** 29/29 new & previously uncited keys cited and present in `.bbl`; `0` LaTeX errors, `0` undefined refs/citations, `0` `Float too large` warnings, `0` `??` strings, and verified double-blind anonymity (`Anonymous authors`, empty `/Author` metadata, zero identity leaks) in `paper_latex/TMLR_2026_BeyondScale/main.pdf`.
- **Pre-existing Base Items Retained Outside Scope:** Duplicate legacy keys (`bookcorpus`, `broken`, `data_dist`, `term`) in pre-existing `dmlr_bib_refs.bib` entries, `math_commands.tex` sentence-line formatting (untouched since `3445f84`), and 10 pre-existing narrow-column text-line overfull warnings in DMLR.
