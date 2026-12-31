# Beyond Scale — Submission assessment, 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-30-2026.md>

**TLDR:** As of 12-30-2026, I would return the scoped revision of *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* to Transactions on Machine Learning Research (TMLR) #10746. I would decline a standalone International Conference on Machine Learning (ICML) 2027 submission on these results. Award NO.

| Decision | Readiness | Evidence behind the judgment |
|---|---:|---|
| TMLR #10746 revision | 7/10 | A reproducible, probe-dependent variability measure with baselines, disjoint batches, uncertainty estimates, counterexamples and a direct order intervention. |
| ICML 2027 | 3/10 | Limited evidence for a decision that Task2Vec improves over cheaper alternatives. The pre-training evidence covers a single domain pair and leaves domain exposure uncontrolled. |
| Best paper | 1/10 | The study explains behavior of one measurement family. It has yet to demonstrate a broadly useful selection rule or a general result about learning. |

These scores express my assessment of the research. The [forum](https://openreview.net/forum?id=3ndFgcqAic) identifies the intended submission. The assessment does not verify its live status or predict an editorial decision.

## What changed

[Experiment 18](https://github.com/brando90/beyond-scale-div-coeff/blob/b932f6a/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/results.md) tested an unresolved alternative to interpreting the earlier 2.72-fold cross-source distance as evidence for semantic diversity. We disrupted order within each of 20,480 passages with all token frequencies fixed. The adapted full distance had a positive order contrast in 10/10 groups of four batches (+0.03584, marginal 95% group bootstrap interval [0.03546, 0.03623]). The blocks-only gap between patent and biomedical batches shrank by 0.00986 [0.00964, 0.01012] and remained positive at 0.02180 [0.02132, 0.02237]. All four one-sided sign tests survived Holm correction (adjusted p = 0.00391 each).

The **average within-source distance** changed by −0.00333 [−0.00413, −0.00266] for blocks alone and −0.00002 [−0.00082, +0.00064] for all filters. The frozen probe with all filters gave a descriptive +0.02306 [0.02209, 0.02392] under the same intervention. A small change in the adapted full-filter estimate cannot establish equivalence. A cheap bigram statistic also responds to this disruption. No experiment here distinguishes subword fragmentation from higher-order structure or validates semantic quality.

## What still limits the paper

- [Experiment 13](../experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/results.md) found lower held-out C4 loss with the mixture in 15/15 configurations (−0.129 nats, 95% bootstrap interval [−0.169, −0.094]). The eight GPT-2 configurations alone gave an inconsistent PubMed versus patent contrast (5/8 negative, two-sided sign p = 0.73). The mixture changes coverage as well as diversity.
- [Experiment 15](../experiments/15_prechecked_topic_length_matched_div_pairs_20Dec2026/results.md) reached its matching targets but 0/6 pairs passed the coefficient manipulation. The training comparison was never made. The earlier two-draw [Experiment 14](../experiments/14_same_support_div_sweep_fixed_budget_13Dec2026/results.md) also failed its manipulation check.
- The four reference scores in [the annotation script](../experiments/06_gpt4_annotation_validation/run_gpt4_annotation.py) are constants. Its archived outputs and the earlier code history do not identify a generating batch configuration. The 26/30 agreement in §3.6 only describes that proxy comparison.

## #1 blocker for a stronger paper

[p 8/10] Preregister a held-out selection experiment across fresh domain pairs. Match token exposure per domain, length, topic and unigram statistics. Specify an independent manipulation check before training. Compare selecting by Task2Vec with random selection and inexpensive lexical baselines at equal training compute. I would reconsider the stronger claim only if the manipulation survives resampling and improves held-out loss over both controls on new domains, with a multiplicity-adjusted interval excluding zero. This is a proposed criterion for the next study, separate from the [frozen Experiment 18 protocol](../experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/PREREG.md).
