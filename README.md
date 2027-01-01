# Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data

> **This is the master repo.** `brando90/beyond-scale-div-coeff` is the standalone (non-fork), actively maintained home of the diversity-coefficient code — it carries the full commit history plus the most recent experiment results. All other related repos are outdated: [`alycialee/beyond-scale-language-data-diversity`](https://github.com/alycialee/beyond-scale-language-data-diversity) is the original root repo, [`brando90/beyond-scale-language-data-diversity`](https://github.com/brando90/beyond-scale-language-data-diversity) is a fork of it (kept mainly for the DMLR 2026 paper LaTeX build files), and [`SudharsanSundar/beyond-scale-SS-fork`](https://github.com/SudharsanSundar/beyond-scale-SS-fork) is a collaborator fork. New development happens here only.

This repository provides the official implementation of the Task2Vec Diversity Coefficient for computing natural language data diversity from the following paper:

**Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data**.
Brando Miranda, Alycia Lee, Sudharsan Sundar, Elyas Obbad, Allison Casasola, Rylan Schaeffer, Sanmi Koyejo.
Under revision at **Transactions on Machine Learning Research (TMLR, submission `#10746`, OpenReview [`3ndFgcqAic`](https://openreview.net/forum?id=3ndFgcqAic))**; earlier workshop version published at DMLR @ ICLR 2024 ([arXiv:2306.13840](https://arxiv.org/abs/2306.13840)).

- **Active Revised Manuscripts:** [TMLR `#10746` double-blind `main.pdf`](paper_latex/TMLR_2026_BeyondScale/main.pdf) · [DMLR mirror `00_dmlr_beyond_scale.pdf`](paper_latex/DMLR_2026_BeyondScale/00_dmlr_beyond_scale.pdf) · [Chronological Mega Tech Report `mega_tech_report.pdf`](paper_latex/mega_tech_report/mega_tech_report.pdf)
- **OpenReview Revision Packet:** [`experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md`](experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md)
- [Experiment 20](experiments/20_task2vec_draw_stability_and_selection_regret_start_01Jan2027/results.md) uses the archived Experiment 19 candidates to distinguish Task2Vec rank variability from repeatable poor choices when selecting training data.
- **Experiment 19** [Results](experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/results.md) · [Preregistration, committed before any data](experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/PREREG.md)
- **Experiment 18** [Results](experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/results.md) · [Frozen plan](experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/PREREG.md) · [Companion Google Doc](https://docs.google.com/document/d/1xkrHND0Jw6Dhm1UG9X6zZlqwuYYkiQKDUgd9i9EI898/edit)

## Submission readiness as of 12-31-2026

**Transactions on Machine Learning Research (TMLR) #10746 — 7/10, ready for a scoped revision. International Conference on Machine Learning (ICML) 2027 — 2/10, no. Award NO.** These are research judgments, not acceptance probabilities. The evidence supports a probe-dependent measure of variability. Experiment 19 tested the strongest utility claim prospectively and found against it. On two fresh domain pairs, picking the highest-diversity candidate never beat random selection (0/6 units, +0.231 nats [+0.109, +0.352]). Its ranking also failed a preregistered reproducibility gate. The manuscripts now say so in the abstract, §3.15 and §5. A clean negative result helps the scoped TMLR paper, but it removes the main route to an ICML contribution.

**#1 blocker experiment for the next wave** [p 7/10] Test incremental validity over unigram entropy. Preregister a known-composition benchmark on fresh domains: mixtures of k = 1, 2, 4 and 8 sources at matched token counts. Require Task2Vec to rank k on held-out draws better than unigram entropy, distinct bigrams and a sentence-embedding Vendi score (paired bootstrap on Kendall τ). Experiment 19 found unigram entropy tracked loss at least as well as Task2Vec on average. Without this test, a reviewer can ask what the coefficient adds over a cheap lexical statistic.

**Brando to-do** [p 9/10] Post the revised TMLR #10746 packet on OpenReview. Only an author can do this. The [anonymous supplementary archive](experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/tmlr_10746_anonymous_supplementary.zip) includes offline replay for Experiment 19, which tests whether the diversity coefficient can guide training-data selection beyond measuring variability.

[Assessment and decision criteria](docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-31-2026.md) · [Previous assessment](docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-30-2026.md)

## Ranked experiments for the TMLR revision

Sorted by relevance to the revision. Intervals are 95% and use the units in the linked reports. Experiment 19 tests signs across six (pair, replicate) units. Experiment 18 tests signs across groups of four batches and reports bootstrap intervals for means. Its order contrast compares distances across orders against distances within each order.

| Rank | Experiment Folder & Commit | Reviewer Objection Tested | Measured Result (n, CI/p) | Section/Appendix Placement |
|---:|---|---|---|---|
| 1 | [`11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/`](experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/results.md) · [`3445f84`](https://github.com/brando90/beyond-scale-div-coeff/commit/3445f84) | Do repeated batches or dependent pairs distort the estimates? | 11 corpora, 20 disjoint batches each. Patent–biomedical mixture 0.1799 [0.1790, 0.1809], batch jackknife. Historical target indexing. | §§2.2, 3.8–3.12 |
| 2 | [`19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/`](experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/results.md) · [`6db820b`](https://github.com/brando90/beyond-scale-div-coeff/commit/6db820b6c41cd7a4db32bb232b9fa95fcb5fb124) | Does choosing data by Task2Vec beat random selection and a cheap lexical baseline at equal tokens and domain exposure? | 48 candidates, 6 units on 2 fresh domain pairs. Gate failed (median ρ 0.607 < 0.7). Versus random +0.231 nats [+0.109, +0.352], 0/6 wins, Holm p=1.000. Versus unigram entropy +0.124 [−0.022, +0.270], 2/6, Holm p=1.000. Unchanged with all embeddings on one GPU type. | Abstract, §3.15, §5 |
| 3 | [`18_matched_token_order_and_domain_separation_start_30Dec2026/`](experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/results.md) · [`b932f6a`](https://github.com/brando90/beyond-scale-div-coeff/commit/b932f6a2548ce64ef79515fc6f33e90a76a6c6db) | Can the probe detect word-piece order when every passage keeps the same unigram counts? | 20,480 passages, 10 quartets. Blocks-only order contrast +0.04934 [+0.04878, +0.04994], Holm p=0.003906. Drop in domain gap +0.00986 [+0.00964, +0.01012], Holm p=0.003906. | §3.14, §5 |
| 4 | [`13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/`](experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/results.md) · [`25e82ec`](https://github.com/brando90/beyond-scale-div-coeff/commit/25e82ec) | Is lower held-out loss separable from exposure to two domains? | Mixture minus best single source on C4, −0.129 nats [−0.169, −0.094] across 15 configurations (bootstrap). Among eight GPT-2 configurations the single-source contrast has p=0.73. | §3.13, §5 |
| 5 | [`16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/`](experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/results.md) · [`7b80a13`](https://github.com/brando90/beyond-scale-div-coeff/commit/7b80a13) | Does the full distance mostly reflect token embeddings? | 94.9–96.7% across 11 real corpora. Maximum identity error 9.16 × 10⁻¹⁶ across 51 decompositions, 48 distinct files. Descriptive. | §3.13, Fig. 9 |
| 6 | [`17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`](experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/results.md) · [`9718ef9`](https://github.com/brando90/beyond-scale-div-coeff/commit/9718ef9) | Can we skip adaptation, and does the same diagnostic work with all probes? | 129 records, 2/6 hypotheses supported. On 11 corpora, frozen versus adapted GPT-2 rank correlation 0.973, Holm p=0.00020. Blocks-only noise separation failed on Pythia. | §§2.1, 2.3, 3.13, Fig. 10 |
| 7 | [`15_prechecked_topic_length_matched_div_pairs_20Dec2026/`](experiments/15_prechecked_topic_length_matched_div_pairs_20Dec2026/results.md) · [`4cc35ae`](https://github.com/brando90/beyond-scale-div-coeff/commit/4cc35ae) | Can we manipulate the coefficient at matched topic, length and exposure? | 0/6 pairs passed, with at least 4 required. All confirmation intervals were negative, including pair 0 at −0.00812 [−0.00953, −0.00671]. No training. | §3.13, Fig. 9 |
| 8 | [`14_same_support_div_sweep_fixed_budget_13Dec2026/`](experiments/14_same_support_div_sweep_fixed_budget_13Dec2026/results.md) · [`9eeccf7`](https://github.com/brando90/beyond-scale-div-coeff/commit/9eeccf7) | Does a within-domain intervention predict loss at fixed compute? | 0/2 draws cleared the +0.012 gate. Mean low-minus-high C4 loss −0.070 nats, draw-level interval [−3.06, +2.92]. | §3.13 |
| 9 | [`07_matched_subset_margin/`](experiments/07_matched_subset_margin/results_summary.md) · [`4899d07`](https://github.com/brando90/beyond-scale-div-coeff/commit/4899d07) | Can downstream margins detect a domain effect? | 25 valid checkpoints. PubMed beat patents on medical questions in 7/7 families (p=0.0078), with no consistent mixture advantage over PubMed. | Downstream benchmarks appendix |
| 10 | [`06_gpt4_annotation_validation/`](experiments/06_gpt4_annotation_validation/summary.md) · [`fe68120`](https://github.com/brando90/beyond-scale-div-coeff/commit/fe68120) | Do automated pairwise judgments agree with the rankings? | 26/30, Wilson interval [70.3%, 94.7%]. Four reference scores lack verified batch settings. No human validation. | §3.6 |
| 11 | [`05_confounding_ablations/`](experiments/05_confounding_ablations/summary.md) · [`fe68120`](https://github.com/brando90/beyond-scale-div-coeff/commit/fe68120) | Is the mixture closer to C4 by unigram overlap? | Frequency-weighted Jaccard falls from 0.364 to 0.281 in the reported comparison. Descriptive. | §3.7 |
| 12 | [`08_ce_slice_decomposition/`](experiments/08_ce_slice_decomposition/results_summary.md) · [`4899d07`](https://github.com/brando90/beyond-scale-div-coeff/commit/4899d07) | Does C4 have enough patent passages to estimate a domain effect? | 6 patent passages among 20,000. Insufficient for the planned comparison. | Excluded, see §3.12 for balanced slices |
| 13 | [`12_epiplexity_and_diversity_lit_review_start_28Nov2026/`](experiments/12_epiplexity_and_diversity_lit_review_start_28Nov2026/results.md) · [`7aa9954`](https://github.com/brando90/beyond-scale-div-coeff/commit/7aa9954) | How does the coefficient relate to other diversity measures? | Literature and bibliography audit. No statistical test. | §4 and related work appendix |

The [integrity audit](experiments/DATA_INTEGRITY_2026-07-22_corrupt_mix_evals.md) explains the two excluded checkpoints. See the [submission record](experiments/09_tmlr_submission/decision.md), [full historical index](https://github.com/brando90/beyond-scale-div-coeff/blob/9718ef9/README.md) and [experiment directory](experiments/) for earlier pipelines, superseded baselines and planning files.

---

## Getting Started
`diversity/` contains the Task2Vec diversity coefficient computation for natural language data. [**See Quick-start**](src/diversity/README.md#quick-start) for a tutorial on computing the diversity coefficient for a language dataset. Run `diversity/runner.sh` to compute Task2Vec embeddings and the diversity coefficient for C4, WikiText-103, and The Pile.

When cloning your main repository in the future, you will need to initialize the submodules as well by using:
```bash
cd ~
git clone --recurse-submodules https://github.com/brando90/beyond-scale-div-coeff.git
```
If you forget to use `--recurse-submodules`, you can still initialize the submodules:
```bash
git clone https://github.com/brando90/beyond-scale-div-coeff.git
cd ~/beyond-scale-div-coeff
git submodule update --init --recursive
```
Note: to push the changes to submodule cd there and do git cmds there.
In the main repo folder to do git pushes/edits to the main repo code.

For all experiments including the `ginc` data set:
`ginc/` contains Generative In-Context learning Dataset from [the original GINC repo](https://github.com/p-lambda/incontext-learning).

Run `ginc/runner_generate.sh` to generate GINC datasets with varying number of HMMs and number of symbols.
Run `ginc/runner_train.sh` to train GPT-2 Transformers on GINC datasets using wandb.

## Conda Install
Create conda env:
```bash
conda create -n beyond_scale_div_coeff python=3.11 -y
conda activate beyond_scale_div_coeff
pip install -e ~/beyond-scale-div-coeff
```

## Venv Install
Create venv python environment:
```bash
deactivate
python3.11 -m venv ~/.virtualenvs/beyond_scale_div_coeff
source ~/.virtualenvs/beyond_scale_div_coeff/bin/activate
pip install --upgrade pip
which python
pip install -e ~/beyond-scale-div-coeff
```

## Acknowledgements
We acknowledge that code in `ginc/` was sourced from [the original GINC repo](https://github.com/p-lambda/incontext-learning).
We thank [Rylan Schaeffer](http://rylanschaeffer.github.io/) for his contributions to updating the scripts in `ginc/` for ease of usage.

## Citation

If you found this repo useful, please cite the arXiv v4 preprint (noting TMLR `#10746` uses updated author order Miranda, Lee, Sundar, Obbad, Casasola, Schaeffer, Koyejo):
```bibtex
@misc{miranda2025scalediversitycoefficientdata,
      title={Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data},
      author={Brando Miranda and Alycia Lee and Sudharsan Sundar and Allison Casasola and Rylan Schaeffer and Elyas Obbad and Sanmi Koyejo},
      year={2025},
      eprint={2306.13840},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2306.13840},
      note={Published as a workshop paper in the Data-centric Machine Learning Research (DMLR) Workshop, ICLR 2024},
}
```
