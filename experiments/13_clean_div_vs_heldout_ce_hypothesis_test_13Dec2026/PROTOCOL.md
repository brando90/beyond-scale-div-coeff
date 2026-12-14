# Experiment 13 — Clean-coefficient re-test of the main hypothesis (diversity beyond scale) — PROTOCOL

- **Written:** 2026-12-13, ~18:25 PT, **before computing any Exp 13 statistic** (the git commit time of this file is the proof). Inputs that were read while designing: the paper text (TMLR_2026_BeyondScale/main.pdf, incl. Tables 8–9 CE values), Exp 11 `results.md` (clean disjoint-batch coefficients), Exp 08 preregistration/summary. No Exp 13 regression, CI, or sign test has been run at the time of writing.
- **Owner:** Grok Bot executor (for Brando Miranda). Compute: Brando's SNAP only (no cloud agents, no Sherlock/FarmShare).
- **Folder:** `experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/`

## 1. Hypothesis (stated precisely from the paper)

The paper's title claim is that the Task2Vec diversity coefficient is "a data quality metric … beyond scale". Operationally (Section 3.1, Fig. 2, contribution 5), the central empirical claim is:

> **H1.** At a fixed model architecture, parameter count and training-token budget (and fixed hyperparameters), pre-training from scratch on data with a **higher Task2Vec diversity coefficient** gives **lower held-out cross-entropy on general web text** (C4 and OpenWebText2 validation), i.e. better generalization to unseen distributions, and the association is not explained by scale (parameters, tokens).

Scope as the paper itself states it: USPTO (patents), PubMed Abstracts, and their 50/50 mixture; 8 GPT-2 configurations (51M–1.5B, 180M–2.2B tokens) + 7 exploratory LLaMA-2 7B runs (6.36M–25.4M tokens); 15 configurations x 3 corpora = 45 rows. Downstream question-level benchmarks are already reported as null and are secondary here.

Known structural problem (stated before results): the design has only **three diversity levels**, and the highest level (the mixture) is also the only corpus that contains **both** source domains. So "diversity" and "covers both domains / is a mixture" are collinear at the top level. The only contrast that changes diversity **without** adding a domain is PubMed vs USPTO (PubMed is more diverse on both legacy and clean coefficients). Also, training-seed replication exists only for LLaMA-2 (runs), not for GPT-2.

## 2. Inputs

- Held-out CE: paper Tables 8–9 (transcribed verbatim into `data/ce_tables_8_9.csv`; checked against the PDF).
- Diversity coefficients:
  - **legacy** (paper): USPTO 0.158, PubMed 0.168, Mix 0.195.
  - **clean** disjoint-batch (Exp 11 A2, N=20x512, GPT-2 probe): USPTO 0.1609, PubMed 0.1729, Mix 0.1799.
- Optional per-document CE on 20,000 C4-val docs from Exp 08 (`beyond_scale_exp08_out/nll_*.npz`, 27 released checkpoints) for document-bootstrap CIs, if reachable.

## 3. Analyses (all fixed in advance)

Scale control: every model has exactly two comparison partners inside its configuration, so all primary tests are **paired within configuration** (configuration fixed effects), which removes parameters, tokens, architecture and token budget.

- **A1 (primary, association):** within-configuration slope of CE on diversity, estimated by OLS with configuration fixed effects (`CE ~ div + C(config)`), separately for C4 and OWT2, with clean coefficients. 95% CI by **cluster bootstrap over the 15 configurations** (10,000 resamples, seed 0). Reported for (a) all 15 configurations, (b) the 8 GPT-2 configurations (primary subset, per the paper's "principal" designation), (c) the 7 LLaMA-2 runs. Legacy-coefficient version reported alongside for comparison.
- **A2 (primary, paired contrasts), per configuration, per eval set:**
  - Mix − USPTO and Mix − PubMed (negative = mix better).
  - PubMed − USPTO (negative = the more diverse single-domain corpus is better; this is the **domain-addition-free diversity contrast**).
  - Mix − best single component (negative = mix beats both).
  Report mean difference with 95% cluster-bootstrap CI over configurations, and exact two-sided sign tests.
- **A3 (scale interaction, "beyond scale"):** does the diversity slope change with model size or token budget? Within-configuration slopes regressed on log10(params) and log10(tokens) across configurations; Spearman correlation of configuration slope with each. Descriptive, with bootstrap CIs.
- **A4 (rank view):** within-configuration Spearman between diversity and CE; count of configurations with negative slope.
- **A5 (secondary):** if Exp 08 per-doc NLLs are reachable, recompute per-model C4 CE with paired document-bootstrap CIs for the A2 contrasts, to check that eval-sample noise is small relative to the effects.

## 4. Pre-registered decision rule

Let "supported" mean the 95% CI excludes 0 in the predicted direction.

1. **Confirmed** requires ALL of:
   - A1 slope negative with CI excluding 0, on both C4 and OWT2, for the GPT-2 subset and for all 15;
   - A2 Mix − best-single < 0 with CI excluding 0 on both eval sets (GPT-2 subset);
   - A2 PubMed − USPTO < 0 with CI excluding 0 on both eval sets (GPT-2 subset) — the check that the association is not only the mixture/domain-coverage effect.
2. **Refuted** if the A1 slope CI lies entirely at or above 0 on either eval set for the GPT-2 subset, OR if Mix is not better than the best single component (Mix − best-single CI entirely ≥ 0) on both eval sets.
3. **Inconclusive** otherwise. In particular, if A1 and the mix contrasts support H1 but the PubMed−USPTO contrast does not (CI includes 0 or is positive), the verdict is **inconclusive**: the data show a *mixture* advantage that cannot be separated from "training on both domains", with only 3 diversity levels from one domain pair.
4. Effect sizes are reported in nats and as a fraction of the CE range across configurations, so "limited" associations are quantified.

## 5. What would make it decisive (if inconclusive)

A design with **more than 3 diversity levels** and mixtures/corpora where diversity varies **without** changing domain coverage of the eval distribution, e.g. training GPT-2 51M–117M at a fixed token budget on ≥6 corpora spanning clean div ≈0.16–0.25 (USPTO, PubMed, USPTO+PubMed, WikiText-103, C4, OpenWebText, SlimPajama, FineWeb) with ≥2 seeds, plus same-diversity controls (e.g. mixtures of two web corpora vs one). This is the natural Exp 14 if compute allows; it is not required to *judge* the existing evidence, only to *resolve* it.

## 6. Folded-in deferred items (secondary to the hypothesis)

From the deferred `13_task2vec_skiphead_fix_and_mix_reruns` plan: (i) prose/Fig 2 legacy 0.195/0.222/0.158–0.168 and Mix1/Mix2 0.235/0.217 still cited; (ii) `task2vec.py` ignores `skip_head_finetune=True` because `_finetune_classifier` reads `classifier_opts['epochs']` (confirmed by code read: `div_coeff.py` passes `'epochs': epochs`); (iii) padded positions unmasked in FIM sampling; (iv) A2 baselines pool 200 docs not 1,000. These affect coefficient *values/robustness*, not the 3-level ordering that drives H1, unless a fix reorders USPTO/PubMed/Mix. They are handled after the hypothesis test and only as far as they bear on it.
