# Experiment 12: Epiplexity Synthesis, Diversity Literature Review & Post-Revision Experiment Roadmap (`11-28-2026`)

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/12_epiplexity_and_diversity_lit_review_start_28Nov2026/results.md>
**As of:** `11-28-2026`
**Scope:** Audit of Cursor's prior review (`experiments/10_literature_review/LIT_REVIEW.md`) against `HEAD` `3445f84`, independent search for missed diversity/pre-training literature (2007–2026), surgical citation/BibTeX fixes for TMLR #10746 & DMLR, full-text summary of Finzi et al. (2026, `arXiv:2601.03220v2`), and prioritized follow-up experiments.
**TLDR:** Cursor's `LIT_REVIEW.md` covered core NLG/instruction-tuning diversity metrics well, but omitted **14 relevant papers** (notably Sam et al. 2025 on similarity metrics for LM pre-training selection, Behnia et al. 2025 on pre-training diversity effects on OOD factual generalization, Lee et al. 2026 Spokes, Jiang et al. 2024 ADO, Xu et al. 2020 $\mathcal{V}$-information, Stirling 2007, Leinster & Cobbold 2012, SoftDedup, BeyondWeb, FineWeb2) and left 3 BibTeX factual bugs plus 3 uncited keys in `dmlr_bib_refs.bib`. All verified citations are integrated cleanly into both TMLR and DMLR alongside an explicit Track 1 / Track 2 follow-up plan.

---

## 1. Audit of Prior `experiments/10_literature_review/` & `dmlr_bib_refs.bib` at `3445f84`

1. **Previously uncited BibTeX keys already sitting in `dmlr_bib_refs.bib`:**
   - `xiao2024cpack` (BGE encoder), `yu2022datadiversity` (graph entropy & max dispersion for generalization), and `ethayarajh2019geometry` (contextual embedding anisotropy) existed in `dmlr_bib_refs.bib` but had `cited=False` in `.tex`. Fixed in `03_experiments.tex`, `04_related_work.tex`, and `99_appendix.tex`.
2. **BibTeX factual discrepancies fixed in `paper_latex/{TMLR,DMLR}_2026_BeyondScale/dmlr_bib_refs.bib`:**
   - `shumailov2024collapse`: corrected published *Nature* (631:755–759) author order (`...Papernot, Nicolas and Anderson, Ross and Gal, Yarin` per Crossref DOI `10.1038/s41586-024-07566-y`).
   - `muennighoff2023scaling`: corrected `year={2023}` (NeurIPS 2023, matching citation key and prose) instead of `2025`.
   - `kunstner2019fisher`: corrected `year={2019}` (NeurIPS 2019, matching citation key) instead of `2020`.
   - Promoted Cursor entries (`shaib2025standardizing`, `esteve2025survey`, `ethayarajh2022vinfo`): fixed arXiv-export years (`2025`, `2025`, `2022` instead of `2026`/`2025`) and stripped internal review notes from `.bib` `note =` fields so draft notes never print in compiled PDF references.
3. **Overlap with Experiment 11 (`3445f84`):** Cursor's `LIT_REVIEW.md` was written before Experiment 11 finished; Experiment 11 already executed Cursor Ideas #1 (partial: SBERT/BGE Vendi & RKE, Distinct-$n$, LDA on 11 corpora), #2 (GINC variety/balance/disparity sweeps), #4 (batch-construction controls + delete-a-batch jackknife CIs), #5 (GPT-2 vs. Pythia-160M vs. Qwen2.5-0.5B probes), #6 (wall-clock & VRAM benchmarks), and #7 (FineWeb vs. FineWeb-Edu vs. USPTO vs. UB).

---

## 2. Fourteen Verified Papers Missed by `experiments/10_literature_review/`

All BibTeX entries are verified against arXiv API XML / Crossref REST API in [new_refs_supplement.bib](new_refs_supplement.bib).

| Tier | Key | Year | Paper | Link | Placement | New Exp? |
|---|---|---:|---|---|---|---|
| **must** | `sam2025similarity` | 2025 | Analyzing Similarity Metrics for Data Selection for Language Model Pretraining (Sam et al.) | https://arxiv.org/abs/2502.02494 | Main Sec. 4 + App. B | Optional |
| **must** | `behnia2025factsinstats` | 2025 | Facts in Stats: Impacts of Pretraining Diversity on Language Model Generalization (Behnia et al.) | https://arxiv.org/abs/2510.16096 | Main Sec. 4 | No |
| **must** | `stirling2007framework` | 2007 | A general framework for analysing diversity in science, technology and society (Stirling) | https://doi.org/10.1098/rsif.2007.0213 | Main Sec. 3.10 & Sec. 4 | No |
| **must** | `leinster2012measuring` | 2012 | Measuring diversity: the importance of species similarity (Leinster & Cobbold) | https://doi.org/10.1890/10-2402.1 | Main Sec. 4 (next to Vendi) | No |
| **must** | `xu2020vinfo` | 2020 | A Theory of Usable Information Under Computational Constraints (Xu et al., ICLR 2020) | https://arxiv.org/abs/2002.10689 | Main Sec. 4 + App. B | No |
| **must** | `jiang2024ado` | 2024 | Adaptive Data Optimization: Dynamic Sample Selection with Scaling Laws (Jiang et al.) | https://arxiv.org/abs/2410.11820 | Main Sec. 4 + App. B | Track 2 |
| **should** | `lee2026spokes` | 2026 | Spokes: Optimizing for Diverse Pretraining Data Selection (Lee et al.) | https://arxiv.org/abs/2606.15216 | Main Sec. 4 | Optional |
| **should** | `zhang2024harnessing` | 2024 | Harnessing Diversity for Important Data Selection in Pretraining LLMs (Zhang et al.) | https://arxiv.org/abs/2409.16986 | Main Sec. 4 | No |
| **should** | `he2024softdedup` | 2024 | SoftDedup: an Efficient Data Reweighting Method for Speeding Up LM Pre-training (He et al.) | https://arxiv.org/abs/2407.06654 | Main Sec. 4 | Track 1 |
| **should** | `maharana2024d2pruning` | 2023 | D2 Pruning: Message Passing for Balancing Diversity and Difficulty (Maharana et al.) | https://arxiv.org/abs/2310.07931 | Main Sec. 4 | No |
| **should** | `guo2025benchmarking` | 2025 | Benchmarking Linguistic Diversity of Large Language Models (Guo et al., TACL 13) | https://doi.org/10.1162/tacl.a.47 | Main Sec. 4 | No |
| **should** | `li2025macro2micro` | 2025 | From Macro to Micro: Probing Dataset Diversity in LM Fine-Tuning (Li et al.) | https://arxiv.org/abs/2505.24768 | Main Sec. 4 | No |
| **should** | `penedo2025fineweb2` | 2025 | FineWeb2: One Pipeline to Scale Them All (Penedo et al.) | https://arxiv.org/abs/2506.20920 | Main Sec. 4 | Optional |
| **should** | `maini2025beyondweb` | 2025 | BeyondWeb: Lessons from Scaling Synthetic Data for Trillion-scale Pretraining (Maini et al.) | https://arxiv.org/abs/2508.10975 | Main Sec. 4 | Track 1 |

### Why These Additions Matter for TMLR #10746 & DMLR
- **`sam2025similarity` (CMU / Google Research):** Directly studies similarity metrics for pre-training diversity selection at 1.7B / 200B-token Pile scale and finds generic retrieval encoders (like standard sentence embeddings) underperform representations computed directly on the target corpus — strong independent corroboration for why Task2Vec probe Fisher geometry adds value beyond off-the-shelf retrieval embeddings.
- **`behnia2025factsinstats`:** Separates statistical diversity from factual generalization mechanisms in pre-training, reinforcing our bounded interpretation (diversity helps general web cross-entropy and OOD fluency, without replacing domain/factual targeting).
- **`stirling2007framework` & `leinster2012measuring`:** Original foundational references behind variety/balance/disparity (used in Section 3.10 & EmbDivBench) and similarity-sensitive Hill numbers (foundation for Vendi Score).
- **`xu2020vinfo` + `jiang2024ado`:** Completes the compute-bounded information lineage around Finzi et al. (2026): inference-only $\mathcal{V}$-information (Xu et al. 2020; Ethayarajh et al. 2022) $\to$ train+eval epiplexity (Finzi et al. 2026) and its empirical link to ADO (Jiang et al. 2024).

---

## 3. Updated Follow-Up Experiment Roadmap (Post-Experiment 11)

Experiment 11 (`3445f84`) completed the core TMLR #10746 revision requirements (matched SBERT/BGE/GPT-2 Vendi + RKE + Distinct-$n$ + LDA on 11 corpora, jackknife CIs + 3-seed variance decomposition, fixed-corpus batching controls, document-grouped GINC variety/balance/disparity + duplication invariance, GPT-2/Pythia-160M/Qwen2.5-0.5B probe sensitivity, domain-stratified MMLU + SHA-256 checkpoint audit). Below are the **remaining high-ROI experiments**, split cleanly between a reserve TMLR Round-2 / camera-ready suite and a follow-up paper.

### Track 1: Cheap Reserve Controls (Low/Medium Single-GPU, No From-Scratch Pre-Training)
1. **`Exp B1` — Graph Entropy + Vendi-$q$ on Sentence AND Task2Vec Fisher Embeddings:** Compute `Yu et al. 2022` graph entropy (EmbDivBench's recommended single default) plus generalized Vendi-$q$ ($q \in \{0.5, 1, 2, \infty\}$; `pasarkar2024vendi`) across SBERT, BGE, E5 (`wang2022e5`), and *existing cached Task2Vec Fisher vectors* on all 11 corpora + GINC sweeps. Closes the remaining gap in Appendix `baseline_metrics`. *(Compute: Low, CPU / 1 RTX A4000, <2h.)*
2. **`Exp B2` — GINC Negative Controls & WRAP Paraphrase Check:** Hold $K=5$ concepts fixed and vary (a) burstiness, (b) within-document token permutation, and (c) symbol-permutation / LLM-rephrased C4 (`maini2024wrap`) to separate structural invariance from surface statistics. *(Compute: Medium, ~4h on 1 A4000.)*
3. **`Exp B3` — True MC Fisher (`legacy_shift_mc_targets=False`) vs. Empirical Fisher vs. Frozen-Head Ablation (`kunstner2019fisher`):** Benchmark the repaired aligned MC Fisher gradient alongside true-token empirical Fisher across the 11 corpora + Pythia/Qwen probes to quantify rank invariance and sensitivity to Kunstner et al.'s critique. *(Compute: Medium, ~4–6h on SNAP A4000/H200.)*
4. **`Exp B4` — Quality-Filtering & Controlled Repetition Sweeps (`muennighoff2023scaling`, `zhou2026repetition`, `wettig2024qurating`, `he2024softdedup`):** Measure how diversity coefficient moves as a fixed 10,240-doc corpus is repeated $1\times, 2\times, 4\times, 8\times$ and contrast raw Crawl (`FineWeb`) vs. classifier-filtered/synthetic subsets (`FineWeb-Edu`, Nemotron-CC / QuRating). *(Compute: Low, ~2–3h on 1 A4000.)*
5. **`Exp B5` — Recursive Synthetic-Data Collapse Trajectory (`shumailov2024collapse`, `guo2024linguistic`, `gerstgrasser2024collapse`, `maini2025beyondweb`):** Track Task2Vec diversity + BGE Vendi + Distinct-$n$ over 3–5 generations of small-LM synthetic regeneration under replace vs. accumulate sampling. *(Compute: Medium, ~6h on SNAP H200.)*

### Track 2: Flagship Follow-Up Direction (Paper / Tech Report)
6. **`Exp C1` — The 2D Data-Value Plane: Epiplexity ($\mathrm{S}_T$) $\times$ Task2Vec Diversity ($\widehat{\mathrm{div}}$):**
   - **Hypothesis:** Neither scalar captures both axes of pre-training data value — uniform noise has high $\widehat{\mathrm{div}}$ and $O(1)$ $\mathrm{S}_T$, whereas a rich homogeneous corpus or reverse-ordered single domain can have high $\mathrm{S}_T$ and moderate $\widehat{\mathrm{div}}$.
   - **Design:** Compute both prequential epiplexity trajectories ($\mu\mathrm{P}$ multi-scale sweep or scaling-law fit + area under loss curve) and $\widehat{\mathrm{div}}$ across: (i) ECA Rules 15 / 30 / 54, (ii) `LB` / `UB`, (iii) GINC variety/balance/disparity sweeps, (iv) 11 real corpora + ADO / DataDecide mixtures. Test whether $(\mathrm{S}_T, \widehat{\mathrm{div}})$ jointly improves OOD loss and downstream transfer prediction over either metric alone. *(Compute: High/Medium on multi-GPU SNAP H200.)*
