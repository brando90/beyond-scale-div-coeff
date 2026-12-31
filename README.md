# Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data

> **This is the master repo.** `brando90/beyond-scale-div-coeff` is the standalone (non-fork), actively maintained home of the diversity-coefficient code — it carries the full commit history plus the most recent experiment results. All other related repos are outdated: [`alycialee/beyond-scale-language-data-diversity`](https://github.com/alycialee/beyond-scale-language-data-diversity) is the original root repo, [`brando90/beyond-scale-language-data-diversity`](https://github.com/brando90/beyond-scale-language-data-diversity) is a fork of it (kept mainly for the DMLR 2026 paper LaTeX build files), and [`SudharsanSundar/beyond-scale-SS-fork`](https://github.com/SudharsanSundar/beyond-scale-SS-fork) is a collaborator fork. New development happens here only.

This repository provides the official implementation of the Task2Vec Diversity Coefficient for computing natural language data diversity from the following paper:

**Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data**.
Brando Miranda, Alycia Lee, Sudharsan Sundar, Elyas Obbad, Allison Casasola, Rylan Schaeffer, Sanmi Koyejo.
Under revision at **Transactions on Machine Learning Research (TMLR, submission `#10746`, OpenReview [`3ndFgcqAic`](https://openreview.net/forum?id=3ndFgcqAic))**; earlier workshop version published at DMLR @ ICLR 2024 ([arXiv:2306.13840](https://arxiv.org/abs/2306.13840)).

- **Active Revised Manuscripts:** [TMLR `#10746` double-blind `main.pdf`](paper_latex/TMLR_2026_BeyondScale/main.pdf) · [DMLR mirror `00_dmlr_beyond_scale.pdf`](paper_latex/DMLR_2026_BeyondScale/00_dmlr_beyond_scale.pdf) · [Chronological Mega Tech Report `mega_tech_report.pdf`](paper_latex/mega_tech_report/mega_tech_report.pdf)
- **OpenReview Revision Packet:** [`experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md`](experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md)
- **Honest Venue & Award Assessment (`12-29-2026`):** [`docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-29-2026.md`](docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-29-2026.md) (building on [`12-28-2026`](docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-28-2026.md)) — **TMLR `#10746`: Strong/Solid Accept (`7.5–8.0/10` post-Exp 17 & Light QA)** · **ICML 2027: No (`3.5–4.0/10`, Reject)** · **Best-Paper Award: No (`1.0–1.5/10`)**.

---

[Experiment 18](experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/PREREG.md) tests whether Task2Vec detects token order and whether the patent–biomedical gap survives shuffling each passage at fixed unigram counts.

## Ranked Experiment-Impact Guide (Sorted Highest-to-Lowest Paper Impact — As of `12-29-2026`)

*All `18` ranked rows covering `22` experiment directories (`00`–`17`, legacy `02_div_vs_llm_bench`, `03_end_to_end_div_pipeline`, and `2024`/`notes_2022_2023` archives) plus `1` standalone data-integrity report, sorted highest-to-lowest contribution to the TMLR `#10746` manuscript.*

| Rank | Experiment Folder | Status / Verdict | Placement | Paper-Impact Rationale (1–2 Sentences) |
|---:|---|---|---|---|
| **1** | [`11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/`](experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/results.md) | **COMPLETE** (Mega-QA PASS) | **Main Paper (`Secs. 2.2, 3.8–3.12`, `Tables 2–4, 7`, `Figs. 5–8`) + OpenReview Packet** | Closes every experimental ask from TMLR reviewers `Scgf`, `816e`, and `4H4L`: fixes the disjoint-batch sampling bug, replaces invalid pair SEs with degree-2 U-statistic jackknife/bootstrap CIs, benchmarks `11` classic/modern corpora against SBERT/BGE/GPT-2 Vendi, RKE, `Distinct-n`, and LDA with 4-stage A4000 timings, and delivers the fixed-corpus batching control (`0.1811 -> 0.2435`), GINC duplication falsification, 3-probe correlation (`GPT-2`/`Pythia-160M`/`Qwen2.5-0.5B`, pairwise $r \ge 0.86$), and SHA-256 checkpoint forensics (`5/5` authentic MMLU macro-CE wins + `2` corrupt mix artifacts exposed). |
| **2** | [`16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/`](experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/results.md) | **COMPLETE** (`max_err = 9.16e-16`, `8/8` pytest, dual-family QA fixed) | **Main Paper (`Sec. 3.13`, `Fig. 9`, `Sec. 5`, `Apps. C.2 & M`) + OpenReview Item 4** | Exact algebraic + empirical anatomy across `51` GPT-2 Fisher analyses (`48` unique matrix files) proving all `transformer.wte` rows supply `94.9%–96.7%` of full Task2Vec (`70.6%–76.0%` strictly disjoint `wte` XOR, `18.3%–23.7%` shared active `wte`; closed-form $f_{\mathrm{XOR}}$ gives $r=0.9947, \rho=1.0000$) and `98.2%–111.4%` of Exp 15's `6/6` confirmation reversal (`81.0%–91.2%` XOR alone; full-pool SVD-100 centroid distance negatively correlates with within-length TTR, $\text{partial } r=-0.241/-0.178$). Also shows `BLOCKS_ONLY` (`83,712` non-embedding filters) drops uniform noise `UB` below every real corpus (`0.00747 < 0.00894–0.01404`) while showing full Task2Vec's uniform-mixture gain arises from `wte` rather than block-curvature expansion. |
| **3** | [`17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`](experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/results.md) | **COMPLETE** (`129/129` JSONs, `2/6` Holm-confirmed, `11/11` pytest) | **Main Paper (`Secs. 2.1, 2.3, 3.8–3.10, 3.13`, `Fig. 10`, `Sec. 5`, `Apps. C.2 & M`) + OpenReview Item 4** | Pre-registered `129`-run Fisher study (`PREREG.md` locked at `3992185`, Holm–Bonferroni $\alpha=0.05$) proving `0`-epoch frozen GPT-2 matches `5`-epoch full Task2Vec ($r=0.9973, \rho=0.9727$) `6.95×` faster (`211.7 s` vs `1,471.8 s`, `H17-B1` confirmed) while `BLOCKS_ONLY` shifts ($\rho=0.355$, `H17-B2` not confirmed), untying `lm_head` from `wte` drops GPT-2 `wte` share `95.2% -> 58.0%` (`H17-A1` not confirmed; `Pythia-160M` `91.0%`, `Qwen2.5-0.5B` `79.1%` with `2.92×` vs `2.97×` closed-form scale ratio), `Pythia-160M` falsifies universal `BLOCKS_ONLY` `UB` rejection (`0.0475 > 0.0164`, `H17-A2` not confirmed), zero-XOR `GINC` is `99.5%` blocks ($K=10-K=1$ $p=0.146$, `H17-C1` not confirmed), and fixed `10,240`-doc cross-domain `BLOCKS_ONLY` is `2.72×` within-domain (exact $\binom{20}{10}$ $p=1.08\times 10^{-5}$, `H17-C2` confirmed). Also reconciles historical vs aligned Bartlett zero-mean Monte Carlo Fisher target indexing ($r=0.9624, \rho=0.9636$, `18.5×` block $g^2$ ratio). |
| **4** | [`13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/`](experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/results.md) | **COMPLETE** (`INCONCLUSIVE`, Mega-QA AGREE) | **Main Paper (`Sec. 3.13`, `Sec. 5`) — Scopes Causal Claim** | Pre-registered re-test of the `15` pre-training triplets (`45` rows) under clean disjoint-batch coefficients (`0.1609 / 0.1729 / 0.1799`): confirms a robust C4 mixture win in `15/15` configs (`-0.129` nats, $t_{14}$ CI `[-0.171, -0.086]`) while proving the sole single-domain contrast (`PubMed - USPTO`) crosses zero on GPT-2 (`-0.065 [-0.165, +0.034]`). Establishes the exact defensible scope of the paper's pre-training claim (two-domain mixture advantage, not isolated diversity causality). |
| **5** | [`12_epiplexity_and_diversity_lit_review_start_28Nov2026/`](experiments/12_epiplexity_and_diversity_lit_review_start_28Nov2026/results.md) | **COMPLETE** (3-stage Mega-QA PASS) | **Main Paper (`Sec. 4`, `App. B`) + Follow-Up Roadmap** | Audits `dmlr_bib_refs.bib`, repairs BibTeX factual bugs, and integrates `29/29` verified citations including Finzi et al. (2026) Epiplexity, Su et al. (2026) EmbDivBench, Sam et al. (2025), Behnia et al. (2025), Stirling (2007), and Leinster & Cobbold (2012). Protects the TMLR revision from missing-citation critiques and defines the Track 2 Epiplexity $\times$ Diversity follow-up paper roadmap. |
| **6** | [`15_prechecked_topic_length_matched_div_pairs_20Dec2026/`](experiments/15_prechecked_topic_length_matched_div_pairs_20Dec2026/results.md) | **COMPLETE** (`AMBIGUOUS`: `0/6` gate pass, Mega-QA AGREE) | **Main Paper (`Sec. 3.13`, `Fig. 9C`) — Honest Disclosure** | Pre-registered `6`-fold topic- and length-matched (`JS <= 0.0002` bits, `\|SMD\| <= 0.067`) within-topic pair screen/confirmation that halted before LM training because `0/6` pairs passed and all `6/6` Task2Vec gaps reversed (`-0.0081` to `-0.0090`, all CIs `< 0`). Directly motivated and enabled Exp 16's decisive `wte` root-cause discovery. |
| **7** | [`07_matched_subset_margin/`](experiments/07_matched_subset_margin/results_summary.md) | **COMPLETE** (`T1 PASS 7/7`, no monotonic diversity win, `n=25`) | **Appendix (`App. H` / `appendix:downstream_benchmarks`) + `Sec. 3.1`** | Pre-registered per-choice log-likelihood margin re-scoring of the `25` authentic checkpoints proves the continuous instrument has power (`PubMed > USPTO` on Medical MMLU in `7/7` families, $p=0.0078$); while `mix` beats `USPTO` `6/6` on HellaSwag/LAMBADA ($p=0.016$), it never significantly beats `PubMed` across T2–T4 (`2/6` MED, `1/6` GEN, `4/6` ARC-Easy, `2/6` HellaSwag, `1/6` WinoGrande, `5/6` LAMBADA), establishing no monotonic question-level diversity effect at this scale. |
| **8** | [`14_same_support_div_sweep_fixed_budget_13Dec2026/`](experiments/14_same_support_div_sweep_fixed_budget_13Dec2026/results.md) | **COMPLETE** (`AMBIGUOUS`, Mega-QA AGREE) | **Main Paper (`Sec. 3.13`) — Replication & Failed Control** | Fixed-budget (`44.9M` GPT-2, `50M` tokens, `2` seeds) USPTO+PubMed study: replicates the `p=0.5` mixture advantage (`-0.105` nats vs PubMed on C4, not exposure-matched) while showing `k=16` cluster concentration failed its pre-registered Task2Vec manipulation check (`-0.0193` draw 0, `+0.0096` draw 1). Exploratory post-hoc `4`-arm rank order (`r=-0.994`) is explicitly kept non-confirmatory. |
| **9** | [`DATA_INTEGRITY_2026-07-22_corrupt_mix_evals.md`](experiments/DATA_INTEGRITY_2026-07-22_corrupt_mix_evals.md) | **COMPLETE** (Audit & Fix) | **Main Paper (`Sec. 3.12`, `Table 7`) + `App. H`** | Forensics report documenting the `2` corrupted/duplicated HuggingFace `UDACA/` mix checkpoints (`204M` and `810M`, bit-identical to `204M-USPTO` and `117M-USPTO`) and resolving the `llama2-pubmed-ckpt-7` provenance label (`0.168`). Recomputed all downstream nulls cleanly at `n=25`. |
| **10** | [`09_tmlr_submission/`](experiments/09_tmlr_submission/decision.md) | **COMPLETE** (Submitted `07-22-2026`) | **Process / Submission Record (Out of Paper)** | Records the venue decision (`TMLR` over `DMLR`), exact submission `#10746` (`3ndFgcqAic`) upload metadata, final author order, and camera-ready checklist. |
| **11** | [`06_gpt4_annotation_validation/`](experiments/06_gpt4_annotation_validation/summary.md) | **COMPLETE** (Audited in Exp 11) | **Main Paper (`Sec. 3.6`, Scoped Proxy Study)** | Automated GPT-4o pairwise diversity agreement study (`26/30 = 86.7%`, Wilson CI `[70.3%, 94.7%]`, $\kappa=0.73$). Retained with explicit disclosure that its four script-constant reference scores have unverified batch-config provenance and do not substitute for human validation. |
| **12** | [`05_confounding_ablations/`](experiments/05_confounding_ablations/summary.md) | **COMPLETE** (Scoped in Exp 11) | **Main Paper (`Sec. 3.7`)** | Token-level vocabulary-overlap and domain-control ablations showing frequency-weighted Jaccard *decreases* for `USPTO+PubMed` vs C4 (`0.364 -> 0.281`), ruling out naive unigram overlap while honestly noting higher-order alignment is not ruled out. |
| **13** | [`03_downstream_benchmarks/`](experiments/03_downstream_benchmarks/summary.md) | **COMPLETE** (Null at `n=25`) | **Appendix (`appendix:downstream_benchmarks`)** | Runs ARC-Easy, HellaSwag, WinoGrande, and LAMBADA across released `UDACA/` checkpoints (`n=25` authentic after corruption exclusion), establishing chance-floor accuracy nulls (`p > 0.18`) that prevent cherry-picking critiques. |
| **14** | [`00_div_vs_benchmark_scores/`](experiments/00_div_vs_benchmark_scores/summary.md) & [`02_div_vs_llm_bench/`](experiments/02_div_vs_llm_bench/README.md) | **COMPLETE** (Superseded by Exp 07/11 A6) | **Appendix (`appendix:downstream_benchmarks`, Historical MMLU)** | Original MMLU accuracy and continuous log-likelihood evaluation pipeline across `UDACA/` checkpoints; per-subject scoring was cleanly rebuilt from raw JSONLs in Exp 07 (`n=25`) and complemented by balanced 250-question slice CEs in Exp 11 A6. |
| **15** | [`08_ce_slice_decomposition/`](experiments/08_ce_slice_decomposition/results_summary.md) | **COMPLETE** (`INCONCLUSIVE` — Excluded) | **Out of Paper (Pre-Registered Exclusion)** | Pre-registered 20k-doc C4 domain-slice CE decomposition (`NEITHER=19,567`, `MED=427`, `PATENT=6`); properly kept out of the manuscript because C4 is 98% general web text and cannot resolve matched-vs-unmatched patent slices (its motivation was later answered cleanly by Exp 11 A6's balanced MMLU slices). |
| **16** | [`02_baseline_diversity_metrics/`](experiments/02_baseline_diversity_metrics/summary.md) | **SUPERSEDED** (Legacy GPT-2 Run) | **Appendix (`App. G`, Cross-Referenced to `Sec. 3.8`)** | Earlier baseline comparison using GPT-2 hidden-state Vendi and `Distinct-n` prior to the disjoint-batch bug fix; superseded as primary evidence by Exp 11 A2 (`Table 2`, matched SBERT/BGE/GPT-2 Vendi, RKE, `Distinct-1..4`, LDA on `11` corpora). |
| **17** | [`04_new_datasets_div_coeff/`](experiments/04_new_datasets_div_coeff/summary.md) | **SUPERSEDED** (Pre-Bugfix Scaffold) | **Out of Paper (Superseded by Exp 11 A2)** | Early scaffold for FineWeb/Dolma/RedPajama affected by the constant-seed streaming shuffle bug (`~0.129` collapse); cleanly superseded by Exp 11 A2 (`Table 2`). |
| **18** | [`01_addressing_openreviews/`](experiments/01_addressing_openreviews/summary.md), [`10_literature_review/`](experiments/10_literature_review/LIT_REVIEW.md), [`03_end_to_end_div_pipeline/`](experiments/03_end_to_end_div_pipeline/README.md), [`2024/`](experiments/2024/), [`notes_2022_2023/`](experiments/notes_2022_2023/) | **ARCHIVE / PLANNING** | **Out of Paper (Provenance & Planning Logs)** | Historical ICLR 2024/2025 + workshop OpenReview compilations, Cursor pre-Exp-11 literature review (audited and superseded by Exp 12), pipeline wrapper scaffold, and 2022–2024 checkpoint/W&B provenance notes. |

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
