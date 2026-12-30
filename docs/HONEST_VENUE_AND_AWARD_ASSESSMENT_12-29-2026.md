# Honest Venue & Award Readiness Assessment — Beyond Scale (12-29-2026)

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-29-2026.md>

**TLDR:** Direct, unvarnished assessment of *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* after completing pre-registered Experiment 17 (`129` cross-probe, weight-tying, `0`-epoch, and non-lexical Fisher decompositions) and single-stage Light Quality Assurance (`agy` `gemini-4-carbon-high`, `1 model, 1 stage`, all `1C/2M/5m` items resolved): **TMLR `#10746` (`3ndFgcqAic`) is ready to upload as a strong Standard-Certification Accept (`7.5–8.0 / 10`; `agy` SAC `7.8 / 10`, `82%–88%` Accept)**, **ICML 2027 remains a clear No (`3.5–4.0 / 10`; `agy` SAC `3.8 / 10`, `10%–15%`, Reject — do not retarget)**, and **Best-Paper / Featured Award remains a clear No (`1.0–1.5 / 10`; `agy` SAC `1.2 / 10`, `1%–2%` Featured / `< 0.1%` ICML Award)**.

- **Date:** `12-29-2026` (As of `12-29-2026 23:40 CST`, building on [`HONEST_VENUE_AND_AWARD_ASSESSMENT_12-28-2026.md`](HONEST_VENUE_AND_AWARD_ASSESSMENT_12-28-2026.md))
- **Paper:** *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data*
- **Current Submission:** Transactions on Machine Learning Research (TMLR) submission `#10746` (OpenReview [`3ndFgcqAic`](https://openreview.net/forum?id=3ndFgcqAic)); workshop precursor at Data-centric Machine Learning Research (DMLR @ ICLR 2024, [`arXiv:2306.13840`](https://arxiv.org/abs/2306.13840)).
- **New Evidence Integrated in Wave 2 (`12-29-2026`, `$0.00` API spend):** `experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/` (`129 / 129` GPU Fisher decompositions pre-registered in `PREREG.md` at `3992185` under Holm–Bonferroni $\alpha = 0.05$, $M = 6$; `1 model, 1 stage` Light QA via `agy` `gemini-4-carbon-high` in [`qa/QA_agy_carbon_high_12-29-2026.md`](../experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/qa/QA_agy_carbon_high_12-29-2026.md) with all `1C/2M/5m` items fixed; `11 / 11` pytest tests passing both in-repo and from a cold extraction of `tmlr_10746_anonymous_supplementary.zip`; `0` BibTeX/LaTeX/Type-3/anonymity warnings).

---

## 1. Direct Answer to Brando's Honesty Prompt

> *"Honestly, what is the state of this project? Do you think it's ready to be submitted (given the results, knowing the manuscript might need more work) to ICML 2027 (or its true target venue)? Or to be an award paper? Be as honest as possible."*

| Target Venue / Tier | Calibrated Readiness (`12-29-2026`, Post-`agy` Light QA) | Direct Verdict & Rationale |
|---|---:|---|
| **TMLR `#10746` (TRUE target venue — active revision on OpenReview `3ndFgcqAic`)** | **`7.5–8.0 / 10`** (`agy` SAC `7.8 / 10`, **`82%–88%` Accept**, Standard Certification) | **YES — UPLOAD NOW.** Every experimental ask from TMLR reviewers `Scgf`, `816e`, and `4H4L` (`experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/`) plus every residual mechanistic question from Wave 1 dual-family Senior Area Chair QA (`experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/` and `experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`) is now empirically closed with valid U-statistic inference, zero overclaiming, and leak-free anonymous code/data (`11/11` cold-ZIP pytest passing). |
| **ICML 2027 Main Track** | **`3.5–4.0 / 10`** (`agy` SAC `3.8 / 10`, `10%–15%`, `Reject`) | **NO — DO NOT WITHDRAW FROM TMLR OR RETARGET TO ICML 2027.** First, dual submission is prohibited while active at TMLR `#10746`, and earlier versions were already rejected at ICLR 2024 and ICLR 2025. Second, even with Experiment 17's clean `6.95×` `0`-epoch speedup and `2.72×` cross-domain block-curvature discovery, the pre-training causal pillar remains limited to sub-convergent small-scale training (`51M–1.5B` GPT-2 at `180M–2.2B` tokens; `6.36M–25.4M`-token LLaMA-2 7B) over **one** domain pair (`USPTO` + `PubMed`), with null downstream accuracy/margin correlations (`p > 0.18` across `25` authentic checkpoints) and no large-scale causal win where Task2Vec beats `1.3 s` `Distinct-n` or `38.4 s` `BGE Vendi` on matched lexical support. |
| **TMLR Featured Certification / Conference Best-Paper Award** | **`1.0–1.5 / 10`** (`agy` SAC `1.2 / 10`, `1%–2%` TMLR Featured / `< 0.1%` ICML Award, `No`) | **NO.** Award papers either establish a clean causal scaling law that changes frontier pre-training practice or introduce a representation that decisively outperforms simpler baselines on downstream utility. Here, `79%–96%` of standard full Task2Vec sits in token embeddings (`58%` when untied on GPT-2), `BLOCKS_ONLY` uniform-noise rejection fails on `Pythia-160M` (`0.0475 > 0.0164`), and fixed-composition pre-training causality remains unisolated (`Experiments 13–15`). Its true strength is **exemplary, self-correcting measurement science** — ideal for TMLR archival publication, not an award contender. |

---

## 2. What Wave 2 (`Experiment 17`) Specifically De-Risked Beyond Wave 1 (`7b80a13`)

Wave 1 (`Experiment 16`) showed `94.9%–96.7%` `wte` dominance on `5`-epoch weight-tied GPT-2, but left four obvious reviewer follow-up attacks open. Experiment 17 (`129` pre-registered runs, `2/6 CONFIRMED`, `4/6 NOT_CONFIRMED` under Holm–Bonferroni $\alpha = 0.05$) closed all four:

1. **Resolved Wave 1 Codex SAC `M6` (`GPT-2` vs. `Pythia-160M` / `Qwen2.5-0.5B` & weight-tying mechanism):**
   - Direct per-layer Hessian decomposition across `gpt2` (`95.17%`), natively untied `pythia160m` (`91.04%`, `0` non-input-prefix active rows), tied `qwen25_0p5b` (`79.05%`, `16.2%–28.2%` blocks; parameter-free $f_{\mathrm{XOR,arch}}^{(m)}$ predicts the `2.97×` `GPT-2 / Qwen2.5-0.5B` scale ratio within `1.8%` at `2.92×`), and explicitly untied `gpt2_untied` (**`57.99%`** `5`-ep / **`57.21%`** `0`-ep vs. tied `95.86%` `0`-ep) causally proves that shared output-head softmax gradients (`wte.weight is lm_head.weight`) drive `+38` percentage points of GPT-2's `95%` `wte` share.
   - Simultaneously falsified universal `BLOCKS_ONLY` uniform-noise (`UB`) rejection on `Pythia-160M` (`0.04748 > 0.01399–0.01644`, `H17-A2` `NOT_CONFIRMED`), preventing us from overclaiming `BLOCKS_ONLY` as a probe-invariant `UB` fix!
2. **Turned Reviewer `816e #2`'s runtime critique & `Section 2.3`'s open question into a `6.95×` practical win (`H17-B1 CONFIRMED`, $p_{\mathrm{Holm}} = 2.00\times 10^{-4}$):**
   - Across all `11` real corpora on single-hardware RTX A4000 ($N = 20 \times 512$), `0`-epoch frozen-probe GPT-2 matches `5`-epoch full Task2Vec rankings at **$r = 0.9973, \rho = 0.9727, \tau = 0.9273$** in **`211.7 s` vs. `1,471.8 s` (`6.95×` speedup)**, while `BLOCKS_ONLY` shifts ($\rho = 0.3545$, `H17-B2` `NOT_CONFIRMED`), explaining *when* `5`-epoch head adaptation is and is not needed.
3. **Proved where non-embedding `BLOCKS_ONLY` curvature carries real signal (`H17-C2 CONFIRMED`, $p_{\mathrm{Holm}} = 6.50\times 10^{-5}$):**
   - On the identical `10,240` `USPTO+PubMed` documents ($N = 20 \times 512$), cross-domain `USPTO × PubMed` `BLOCKS_ONLY` distance (`0.04892`) is **`2.72×`** within-domain distance (`0.01797`, exact $\binom{20}{10}$ two-sided permutation $p = 2 / 184{,}756 = 1.08\times 10^{-5}$), and on zero-XOR `50`-symbol `GINC` grammars Transformer blocks supply **`99.51%–99.58%`** of Task2Vec (`H17-C1` $K=10 - K=1$ `+0.01345 [-0.00526, +0.03216]`, $p = 0.146$, reported transparently as `NOT_CONFIRMED`).
4. **Caught and corrected a subtle `Section 2.1` Monte Carlo target-indexing provenance bug + eliminated all `7` BibTeX warnings:**
   - Audited commit timestamps (`3445f84` at `13:55 PST` vs. `Exp 11` runs at `13:14 PST` on `11-28-2026`) and proved via Bartlett's zero-mean score identity why historical `legacy_shift_mc_targets=True` (`Tables 1–3`, `Exps 14–15`) had `18.5×` larger median block squared gradients than exact aligned `legacy_shift_mc_targets=False` (`Exp 17`), while verifying `11`-corpus ranking agreement ($r = 0.9624, \rho = 0.9636$) and correcting `02_method.tex` and `openreview_revision_response.md`.

---

## 3. Remaining Honest Risks & Future Follow-Up Boundary

1. **Residual TMLR `#10746` risks (low, transparently mitigated):**
   - `Section 3.1` (`Tables 8–9`, `Figure 2`) retains historical `0.158–0.195` diversity labels (cross-referenced to repaired `0.1609–0.1799`), and `Section 3.6` retains four hard-coded script reference scores with unverified batch-config provenance (explicitly disclosed).
   - A reviewer focused strictly on practitioner cost-benefit may conclude that `1.3 s` `Distinct-n` and `38.4 s` `BGE Vendi` suffice for routine corpus screening — which our revised `Section 3.8` and `Section 5` explicitly endorse!
2. **What a separate future conference paper (`ICML` / `NeurIPS`) would require (do NOT mix into TMLR `#10746`):**
   - Multi-billion-token (`>= 5B–10B` tokens) pre-training across `>= 6–10` multi-domain mixtures explicitly matched on lexical support XOR and unigram entropy, testing whether `5`-epoch `BLOCKS_ONLY` curvature + Epiplexity (`Finzi et al., 2026`, `experiments/12_epiplexity_and_diversity_lit_review_start_28Nov2026/`) predict held-out cross-entropy and downstream capability emergence beyond `BGE Vendi` and `Distinct-n`.

---

## 4. Ranked Human Actions for Brando (Vacation Triage)

1. **`[p 10/10]` Upload `paper_latex/TMLR_2026_BeyondScale/main.pdf` and `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/tmlr_10746_anonymous_supplementary.zip`, and post `openreview_revision_response.md` on OpenReview (`3ndFgcqAic`).**
2. **`[p 7/10]` Review and send `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/email_to_ae_giannis_daras_draft.md` to TMLR Action Editor Giannis Daras** once the OpenReview revision is live.
