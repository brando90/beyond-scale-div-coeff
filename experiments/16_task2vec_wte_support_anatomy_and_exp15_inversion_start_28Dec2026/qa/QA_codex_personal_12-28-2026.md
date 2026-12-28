# Adversarial QA report — 12-28-2026

**VERDICT: HOLD**

| Severity | Count |
|---|---:|
| 🔴 CRITICAL | **1** |
| 🟠 MAJOR | **11** |
| 🟡 MINOR | **12** |
| Pytest | **8/8 passed** |

**Recommendation — Do not upload the current TMLR revision.** Experiment 16 contains a genuinely valuable measurement result. The exact additive decomposition checks out, and the central numerical correlations reproduce. Several manuscript claims, however, attribute substantially more of the measured distance to token-support differences than the decomposition establishes.

I performed this audit against `4cc35aea4df31452272e112feac4e65e377ccef3`. No files were edited, committed, or pushed. Independent review completed with **1 model, 1 stage**.

---

## 1. Independent numerical verification

I recomputed the statistics directly from `exp16_hess.json` and `exp16_lex.json`, independently of the analysis script's summary calculations.

### Experiment 16 results

| Quantity | Independent result | Assessment |
|---|---:|---|
| Decompositions / unique file hashes | 51 / 48 | ✅ |
| Maximum recorded identity error | 9.15934 × 10⁻¹⁶ | ✅ |
| Maximum residual from summing saved additive contributions | 8.33 × 10⁻¹⁷ | ✅ |
| Full token-embedding contribution | 94.8706–96.6743% | ✅ |
| Exclusive-token contribution | 70.5990–76.0466% | ✅ |
| Shared active-token contribution | 18.3438–23.7313% | ✅ |
| Below-threshold token contribution | 1.5217–1.8428% | ⚠️ Omitted from explanation |
| Non-embedding contribution | 3.3034–5.0990% | ✅ |
| Closed-form Pearson correlation | 0.99465683 | ✅ |
| Closed-form Spearman / Kendall | 1.0000 / 1.0000 | ✅ |
| Closed-form nominal Pearson p-value | 3.46087 × 10⁻¹⁰ | ✅ |
| Raw Fisher-support XOR Pearson | 0.99319844 | ✅ |
| Blocks-only Pearson / Spearman / Kendall | 0.84188 / 0.80909 / 0.63636 | ✅ |
| Uniform-noise blocks-only score | 0.0074707 | ✅ |
| Experiment 14 lexical XOR Pearson | 0.99768646 | ✅ |
| Experiment 15 confirmation lexical XOR Pearson | 0.99594070 | ✅ |
| Experiment 15 screening lexical XOR Pearson | 0.99628893 | ✅ |
| Input overlap with active Fisher rows | 89.8387% mean | ✅ |

All 13 rows of the Experiment 11 decomposition table in [results.md:34–46](experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/results.md#L34) agree at their displayed precision.

### Independent Experiment 15 decomposition

All differences are HIGH minus LOW. The confidence intervals below are nominal two-sided 95% Student-t intervals across six folds.

| Metric | Confirmation mean | 95% CI | t₅ | p |
|---|---:|---:|---:|---:|
| Full Task2Vec | −0.008575 | [−0.008925, −0.008226] | −63.14 | 1.89 × 10⁻⁸ |
| All token embeddings | −0.009109 | [−0.009768, −0.008449] | −35.48 | 3.35 × 10⁻⁷ |
| Exclusive-token contribution | −0.007363 | [−0.007934, −0.006792] | −33.17 | 4.68 × 10⁻⁷ |
| Shared active-token contribution | −0.001578 | [−0.001799, −0.001357] | −18.32 | 8.91 × 10⁻⁶ |
| Additive block contribution | +0.000532 | [+0.000045, +0.001019] | +2.81 | 0.0376 |
| Renormalized blocks-only score | +0.000528 | [−0.000068, +0.001123] | +2.28 | 0.0716 |
| Input-token XOR count | −556.79 | [−585.43, −528.14] | −49.97 | 6.10 × 10⁻⁸ |

The distinction between the two block measurements is consequential. A two-sided exact sign-flip sensitivity check gives p = 0.0625 and 0.125 respectively. Neither supports a strong confirmatory claim with six folds.

### Lexical analysis

| Statistic | USPTO | PubMed |
|---|---:|---:|
| Documents | 89,468 | 204,232 |
| Unadjusted Pearson correlation | +0.183439 | −0.003070 |
| Partial correlation controlling log length | −0.240566 | −0.178300 |
| Partial-correlation t-statistic | −74.132 | −81.889 |
| Near-centroid higher type-token ratio | 285/320 | 292/320 |
| Additional unique tokens in LOW | 1,178–1,411 | 2,612–2,777 |

The partial correlations and t-statistics reproduce from the saved component correlations. The raw document-level vectors are unavailable locally, so the original per-document computation and stratum counts could not be independently regenerated.

### Cross-check against HEAD

I retrieved the Experiment 11 per-run JSONs from the **committed anonymous ZIP**, and Experiment 14 and 15 JSONs directly from the Git object at `4cc35ae`.

| Reference | Runs | Maximum absolute mean discrepancy |
|---|---:|---:|
| Experiment 11 A2 | 13 | 1.31 × 10⁻⁷ |
| Experiment 14 A1 | 5 | 8.32 × 10⁻⁸ |
| Experiment 15 screen | 12 | 7.53 × 10⁻⁸ |
| Experiment 15 confirm | 12 | 7.49 × 10⁻⁸ |

All 42 comparisons pass the stated `1e-6` tolerance. All nine additional multiseed estimates agree with the corresponding first-15-batch distance matrices.

The three Experiment 16 tests pass directly. The complete suite passes with an in-memory Hugging Face dataset cache and persistent-worker shared memory disabled because the filesystem sandbox prohibits temporary-file creation.

---

## 2. Algebraic audit

### Exact identity — PASS

For nonzero normalized vectors, the derivation is correct.

\[
\frac12\|\hat u-\hat v\|_2^2
=\frac12(1+1-2\langle\hat u,\hat v\rangle)
=1-\cos(u,v).
\]

Partitioning the coordinates preserves additivity exactly. The implementation at [extract_exp16_from_snap.py:70–100](experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/extract_exp16_from_snap.py#L70) implements this correctly.

The GPT-2 coordinate count also checks out.

\[
50{,}257+1{,}024+83{,}712=134{,}993.
\]

### Closed-form approximation — CONDITIONAL PASS

Let \(a=|S_i\setminus S_j|\), \(b=|S_j\setminus S_i|\), and \(c=|S_i\cap S_j|\). Assume exclusive coordinates have idealized values of zero and one, and shared and active block coordinates have values of one half.

Writing \(K=(c+P_{\rm blk})/4\), the resulting cosine distance is

\[
d_{\rm ideal}=1-\frac{K}{\sqrt{(a+K)(b+K)}}.
\]

The reported formula follows when \(a=b\), or approximately when the two norms are sufficiently similar.

\[
f_{\rm XOR}
=\frac{(a+b)/2}{(a+b)/2+K}.
\]

The manuscript omits this balancing assumption.

The approximation also underestimates **all 11 real-corpus scores**, with mean absolute error **0.03352** and mean relative error **15.42%**. Its perfect in-sample rank agreement is impressive. Its absolute calibration is substantially weaker.

---

## 3. Critical finding

### C1. The headline attributes the entire embedding contribution to XOR

**Affected locations**

- Both manuscripts, `03_experiments.tex:374–377,383,392–393`
- Both manuscripts, `05_discussion.tex:11`
- `analyze_and_plot_exp16.py:255–261,312`
- `openreview_revision_response.md:23`
- `README.md:24`
- `HONEST_VENUE_AND_AWARD_ASSESSMENT_12-28-2026.md:16–17,34–37`
- `mega_tech_report/results/16_wte_support_anatomy.tex:5,8`

The manuscript repeatedly conflates three different quantities.

| Contribution | Real-corpus score | Experiment 15 confirmation gap |
|---|---:|---:|
| All `wte` coordinates | 94.87–96.67% | 98.19–111.37% |
| Exclusive active `wte` coordinates | **70.60–76.05%** | **80.97–91.22%** |
| Exclusive active `wte`, pooled across confirmation | — | **85.86%** |

Figure 9C explicitly says **“wte XOR drives 100% of inversion.”** The plotted bars actually represent all token-embedding coordinates.

The uniform-noise explanation repeats the same error. Its total embedding share is 98.97%, while its exclusive-token share is **64.78%**, with another 33.16% from shared active rows.

Evidence: `exp16_hess.json:586–604`, `exp15_decomposition.csv:8–13`, `results.md:46,52,77–83`.

This is the principal submission blocker because it materially changes the claimed scientific discovery.

---

## 4. Major findings

| ID | Exact location | Verified discrepancy |
|---|---|---|
| **M1** | `results.md:21–24`; `03_experiments.tex:384–388`; `extract_exp16_from_snap.py:27,104–108` | The closed form omits the equal-norm assumption, positional contribution, threshold residuals and shared-coordinate variation. Its fixed 81,830 active-block count is an empirical constant. Actual real-corpus jointly active counts range from 80,523 to 81,999. |
| **M2** | `results.md:93`; venue assessment `:56` | The claimed necessity of approximately 800 additional XOR tokens for a 0.012 diversity gap is mathematically unsupported. I constructed a counterexample using the actual extractor. Holding XOR at 8,000 and shared support at 5,000, changing shared-row weights alone increased distance from 0.155403 to 0.173569, a **+0.018165** change. |
| **M3** | `results.md:62–69`; `03_experiments.tex:390–392`; `extract_exp16_from_snap.py:262–288`; `experiments/15_…/prep_pairs.py:30–54` | The partial correlation controls continuous log length. The 320-stratum diagnostic splits documents at the median distance. Experiment 15 instead partitions six folds within strata and splits by cumulative token mass. These are different analyses. The diagnostic cannot establish the claimed exact causal mechanism. |
| **M4** | `results.md:22`; `03_experiments.tex:384`; `extract_exp16_from_snap.py:377–392` | The 89.8% overlap is measured over all active Fisher rows in Experiment 15 confirmation arms. The manuscript applies it to XOR rows. The remaining 10.2% are also attributed entirely to sampled output tokens without recording the actual sampled targets. |
| **M5** | `results.md:8,83,86`; `03_experiments.tex:392`; `analyze_and_plot_exp16.py:102–104,126–127`; mega report `results/16_…tex:8,18` | The manuscript attaches the blocks-only t-statistic to the additive block contribution. Confirmation gives **t = 2.809, p = 0.0376** for additive blocks versus **t = 2.279, p = 0.0716** for blocks-only. Screening gives p = 0.273 versus 0.430. |
| **M6** | `results.md:53–55`; `03_experiments.tex:393–395`; `05_discussion.tex:11`; mega report `results/16_…tex:24–25` | The cross-probe and mixture explanations exceed the evidence. Qwen's 348,032-coordinate count is correct, but its active support and Fisher decomposition were never measured. The observed average GPT-2/Qwen ratio across eight matched corpora is 2.356. For Mix minus USPTO, XOR accounts for 68.49% and shared active rows account for 34.49%. Exclusive vocabulary expansion alone cannot explain the complete difference. |
| **M7** | `results.md:50,85,87`; `03_experiments.tex:388–392`; `analyze_and_plot_exp16.py:128–132` | The 12-arm correlation treats six paired constructions as independent observations. Within the confirmation LOW and HIGH arms separately, Pearson correlations are only **0.615** and **0.113**. The six paired differences give **r = 0.783, p = 0.0654**. The pooled correlation is descriptive evidence dominated by arm separation. |
| **M8** | `.gitignore:172`; `tests/test_exp16_wte_anatomy.py:11–13,34–46,60–81`; `results.md:100–103`; OpenReview response `:9,23,25` | All six Experiment 16 output files are ignored by Git. The Experiment 11 files referenced by tests are also ignored outside the ZIP. The committed anonymous ZIP contains 69 entries and no Experiment 13–16 analysis. A clean checkout cannot reproduce these tests as written. |
| **M9** | `02_method.tex:30–33`; `src/diversity/task2vec.py:295–328`; `experiments/11_…/run_exp_a2_baselines_modern.py:264–278`; `experiments/15_…/sched_exp15.sh:33` | The manuscript says all tables used historical shifted Monte Carlo targets. The currently committed A2 launcher omits the compatibility flag, and the implementation defaults to aligned targets. The archived ZIP has the same discrepancy. The historical runtime setting remains unverified, and the released replay path disagrees with the stated method. |
| **M10** | `mega_tech_report/results/14_same_support_div_sweep.tex:14–17`; Experiment 14 `outputs_A1/exp14_A1_results.json:55–86` | All four WikiText-103 subset means are wrong. Correct values are listed below. One reported comparison with the full-pool sweep consequently changes direction. |
| **M11** | `README.md:28`; `experiments/07_matched_subset_margin/results_summary.md:13–21`; `99_appendix.tex:606` | The guide says T2–T4 are null and Mix beats PubMed at most 2/6 times. ARC-Easy is 4/6 and LAMBADA is 5/6. HellaSwag and LAMBADA each show 6/6 Mix wins over USPTO, p = 0.016. The overall absence of a graded diversity effect remains defensible. |

### Corrected technical-report values

| Experiment 14 arm | Reported WikiText-103 CE | Verified two-seed mean |
|---|---:|---:|
| LOW1 | 7.902 | **8.026** |
| HIGH0 | 7.775 | **7.913** |
| HIGH1 | 7.721 | **7.833** |
| LOW0 | 7.530 | **7.731** |
| Full-pool p = 0.5 | 7.583 | 7.583 |

The incorrect LOW0 value makes it appear to outperform the full-pool mixture on WikiText-103. The actual LOW0 result is worse by 0.148 nats.

---

## 5. Minor findings

| ID | Location | Discrepancy |
|---|---|---|
| m1 | `results.md:77–82` | All six input-token XOR gaps differ from the saved JSONs. Correct values in pair order are **−526.5, −543.1, −591.6, −531.8, −583.9, −563.9**. The reported mean −556.8 is correct. |
| m2 | `results.md:69,87` | Confirmation HIGH Distinct-2 is 0.613115, rounding to **0.6131**. LOW0 exceeds HIGH0 by 894.9 lexical XOR tokens and HIGH1 by 882.1. |
| m3 | `03_experiments.tex:383`; `exp16_hess.json:776` | WikiText-103 positional-embedding share is **0.050487%**, violating the stated strict bound below 0.05%. |
| m4 | `analyze_and_plot_exp16.py:256,260,280`; `03_experiments.tex:375–376`; `02_method.tex:79` | Panel A combines below-threshold rows with shared active rows. Panel B uses 1.96 times jackknife standard error despite the specified Student-t convention. |
| m5 | `03_experiments.tex:369`; OpenReview response `:23`; mega report `results/16_…tex:8` | There are 51 analyses from 48 unique matrix files. Three seed-42 matrices are reused with truncated batch counts. Calling these 51 saved runs overstates distinct provenance. |
| m6 | `03_experiments.tex:363`; OpenReview response `:23`; Experiment 14 `results.md:8–10` | “No language models were trained” needs explicit restriction to Experiment 15. Experiment 14 completed eight primary training runs and ten secondary runs. |
| m7 | `openreview_revision_response.md:12,38–39,45`; `99_appendix.tex:641,734` | The historical uncertainty figure is now **Figure 13**, and the distribution figure is **Figure 14**. The response still refers to Figures 12 and 13. |
| m8 | `README.md:19,23,27` | There are 17 ranks covering 21 folders plus one standalone integrity report. The minimum three-probe pairwise Pearson correlation is **0.8623**. Unescaped pipes in `\|SMD\|` truncate the Experiment 15 rationale in a Markdown table render. |
| m9 | `README.md:93–101` | The updated submission author order agrees with Experiment 09. The BibTeX citation for [arXiv version 4](https://arxiv.org/abs/2306.13840) uses a different author order from that published version, which lists Casasola and Schaeffer before Obbad. |
| m10 | Venue assessment `:4,15–17,38,44,54` | The TMLR PDF is **44 pages**, exceeding the stated 42–43. The acceptance and award percentages have no documented calibration. “Every claim … 100% calibrated” and “everything is verified” conflict with the findings above. |
| m11 | `mega_tech_report.tex:6,11–13`; `mega_results.tex:5–10`; report pages 3 and 8 | The report describes itself as containing every repository result but covers only Experiments 11–16. The RPS/TVD boilerplate is unrelated. Page 3 contains one orphaned bullet. Page 8's table reaches approximately 5.3-point text. Repository-relative PDF links also lack a usable repository base URL. |
| m12 | `mega_tech_report/results/13_clean_div_ce_retest.tex:15,18`; `results/15_topic_length_matched_gate.tex:19`; `03_experiments.tex:363` | Repeated rounding creates small inconsistencies. The full-precision worst confirmation gap is −0.00894966. At five decimals use −0.00895. Pair 5's screen gap, confirmation LOW and HIGH round to −0.00887, 0.17668 and 0.16773. The two affected Experiment 13 interval endpoints round directly to −0.185 and −0.011. |

---

## 6. Manuscript, anonymity and consistency checks

| Check | Result |
|---|---|
| [TMLR main.pdf](paper_latex/TMLR_2026_BeyondScale/main.pdf) | 44 pages, anonymous author block, empty author metadata |
| [DMLR PDF](paper_latex/DMLR_2026_BeyondScale/00_dmlr_beyond_scale.pdf) | 58 pages, named authors as expected for this mirror |
| Shared manuscript files | Six shared section files, bibliography and new figure byte-identical |
| Rendered Figure 9 | Identical image pixels in both PDFs, TMLR p. 17 and DMLR p. 22 |
| Unresolved `??` references | Zero across all three PDFs |
| Anonymous supplement | No direct personal names, account identifiers or local user paths found in the identity scan |
| README ranked links | **22/22 exist**, plus all five introductory artifact links |
| Experiment 12 bibliography | **29/29** newly introduced or previously uncited keys present in the TMLR bibliography |
| `git diff --check 4cc35ae` | Passed |

**Abstract, introduction and Section 3.1.** The existing associational framing remains broadly consistent with the revised causal limitation. The legacy diversity values 0.158, 0.168 and 0.195 and the new 0.1609, 0.1729 and 0.1799 are different measurement protocols. That distinction should be more explicit in the abstract and introduction.

**Section 3.8.** The ordering of the real corpora, elevated single-token reference, and uniform-noise scores reproduce. Calling uniform noise a reliable ceiling needs to remain specific to the full metric.

**Experiment 13.** I checked all 45 Appendix training rows against the analysis CSV. The main substantive conclusion survives.

- Mix beats the better individual domain on C4 in **15/15 configurations**, mean −0.12888 nats, 95% t interval [−0.17137, −0.08639].
- PubMed minus USPTO across the eight GPT-2 configurations is **−0.06537** [−0.16485, +0.03410].
- The independent Experiment 14 secondary sweep difference is **−0.10501** versus PubMed.
- The Experiment 13 Student-t intervals were introduced in the subsequent robustness addendum, as documented in `experiments/13_…/results.md:74–82`. The preregistered verdict remains inconclusive.

**Anonymity verdict.** I found no direct double-blind identity leak in the rendered TMLR manuscript or existing anonymous archive. Ordinary third-person citations to the authors' previous research are appropriate. The named DMLR manuscript, technical report and repository README are unsuitable as anonymous supplementary artifacts.

---

## 7. Independent Senior Area Chair assessment

I used the [TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html) and [ICML reviewer instructions](https://icml.cc/Conferences/2026/ReviewerInstructions) as evaluation guides. These are my own normalized scores out of ten.

| Venue | Current score | Independent recommendation |
|---|---:|---|
| **TMLR #10746** | **5.5/10** | Major revision required |
| **TMLR after verified corrections** | **7–7.5/10** | Plausible accept |
| **ICML main track** | **4/10** | Reject |
| **Best Paper / Outstanding certification** | **1.5/10** | No |

### TMLR

The strongest contribution is the discovery that a computationally expensive, adaptation-conditioned Fisher diversity measure is overwhelmingly concentrated in token embeddings, together with an exact method for quantifying that concentration.

The corrected sampling, matched baselines, fixed-corpus controls, checkpoint forensics and transparent failed manipulations constitute substantial supporting work.

TMLR explicitly prioritizes whether the evidence supports the claims. The current manuscript fails that criterion in its central new mechanistic explanation. The underlying empirical results appear strong enough to support a revised, carefully scoped contribution.

### ICML

The measurement study is interesting, but the incremental information provided by full Task2Vec beyond inexpensive lexical statistics remains unresolved. The matched runtime measurements give approximately **1,145×** the cost of Distinct-n. Both fixed-composition attempts failed to isolate the proposed downstream effect.

### Award

The four principal limitations are the lack of demonstrated incremental predictive utility, narrow training domains, unresolved causality and absent cross-probe mechanistic validation. The current evidence does not justify award consideration.

### What would most change my judgment

The decisive experiment would compare full Task2Vec, blocks-only Task2Vec and lexical support on held-out corpus mixtures explicitly matched for lexical XOR, then test whether the remaining signal predicts held-out cross-entropy across independently constructed mixtures.

That experiment would establish whether the method contributes information beyond its dominant lexical component. It would materially strengthen the conference case. It is unnecessary for a suitably narrowed TMLR measurement paper.

---

## 8. Submission priorities

1. **[p 10/10]** Correct the XOR attribution everywhere, including Figure 9, discussion, OpenReview response and technical report.
2. **[p 10/10]** Remove the unsupported mathematical necessity claim and distinguish additive block contributions from renormalized blocks-only scores.
3. **[p 10/10]** Reconcile the historical Fisher-target implementation and include the necessary Experiment 13–16 reproducibility artifacts.
4. **[p 9/10]** Repair the four WikiText-103 values, six lexical XOR gaps, README claims and stale figure references.
5. **[p 9/10]** Replace the strong-accept readiness assessment with a conditional verdict until these corrections are independently verified.

**Audit boundary.** I verified the supplied aggregate JSONs, committed reference records, saved distance matrices, analysis code, rendered PDFs and tests. The original 48 remote Hessian matrices and document-level caches were unavailable in this checkout. Consequently, the reported machine-precision error is independently confirmed from the saved records and algebra, without a fresh extraction of every raw matrix.

**TLDR-end:** [beyond-scale-div-coeff: read-only adversarial QA] **HOLD — 1 critical, 11 major and 12 minor findings.** The core decomposition and correlations reproduce. The full embedding contribution is approximately 95%, while exclusive token support contributes approximately 71–76%. Correcting that distinction and the reproducibility issues is essential before TMLR upload.