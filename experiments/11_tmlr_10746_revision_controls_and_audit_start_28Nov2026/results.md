# Experiment 11: TMLR #10746 / DMLR Revision Controls, Reproducibility Audit & Baselines — Results

- **Status:** `COMPLETED` (`11-28-2026`)
- **Paper:** *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* (TMLR #10746, OpenReview `3ndFgcqAic`)
- **Experiment Folder:** `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/`
- **Compute Used:** Free Stanford SNAP `mercury2` (`RTX A4000`, 16 GB) + `skampere2` (`H200`, GPUs `6`–`7`) (`$0.00` API cost)

---

## Exp A1: Code Bug Fixes & Deterministic Audit (`COMPLETED`)
1. **Disjoint Batch Sampling (`src/diversity/div_coeff.py`):** Removed constant-seed per-iteration `.shuffle(seed=seed)` inside the batch loop (which previously caused old scripts `04_new_datasets_div_coeff` and `05_confounding_ablations` to repeat identical batches and collapse to `~0.129`). Replaced with single-shuffle `sample_disjoint_batches()` and per-batch seed `seed + batch_num`. Verified `50/50` disjoint documents on both streaming and map-style datasets in `tests/test_div_coeff_disjoint_and_ci.py` (**3/3 pytest passing**).
2. **Lower-Bound Bug Fix (`src/diversity/lower_upper_div_bounds.py`):** Fixed `gen_lb_seq` to pick one fixed non-EOS token outside the sequence loop via `_pick_single_non_eos_token_id`, yielding vocabulary `{eos, fixed_tok}` as defined in Section 2.3.
3. **Probe Generalization & Speedup (`src/diversity/task2vec.py`):** Generalized `_get_lm_head` (`lm_head` / `embed_out`), resolved `ignore_index` from probe tokenizer/config (removing hardcoded `50256`), fixed inverted `finetune` boolean guard (`epochs=5` when adapting classifier head), added deterministic `torch.manual_seed`/`cuda.manual_seed_all`, froze non-head params during head adaptation, and removed Arrow DataLoader overhead.
4. **Valid Batch-Level U-Statistic Uncertainty (`src/diversity/task_similarity.py`, `stats_ci.py`):** Implemented leave-one-batch-out jackknife ($t_{N-1}$ 95% CI), unbiased batch-level bootstrap (resampling batch indices strictly over off-diagonal $i \neq j$), and two-sample U-statistic difference Wald/bootstrap tests.
5. **GPT-4o Validation Audit (`audit_outputs/gpt4_audit.json`):** Verified from `experiments/06_gpt4_annotation_validation/expt_results/gpt4_annotations.csv`: **`26/30 = 86.7%` agreement** (95% Wilson CI `[70.3%, 94.7%]`, Cohen's $\kappa = 0.7345$), reconciling the stale `24/29 = 82.8%`, $\kappa = 0.655$ string in `03_experiments.tex`. All 4 disagreements occur on `C4` (`0.208`) vs `OpenWebText` (`0.199`).
6. **Tables 3–5 & Run Census (`audit_outputs/table3_4_5_audit.json`, `audit_outputs/run_census_summary.json`):** Checked all `90` `CE (PPL)` pairs; fixed `exp(7.83) = 2514.9` (was `2154.6`) and `exp(7.54) = 1881.8` (was `11881.9`), Table 4 caption C4/OWT2 swap, Table 3 `Pile-CC` caption mismatch, Appendix J.2 epochs (`10 -> 5`), 4 commented GPT-2 configs, and reconciled `44` training runs -> `27` HF `UDACA/` checkpoints -> `25` distinct authentic checkpoints.

---

## Exp A2: Matched-Baseline & Modern Pre-Training Corpus Evaluation (`COMPLETED`)
**Setup:** Identical $N=20 \times 512$ disjoint documents per real corpus (sequence length `128`, `seed=42`; $N=15 \times 512$ for `lb` and `ub`). Resampling unit for all 95% CIs is $N$ disjoint batches (leave-one-batch-out jackknife $t_{N-1}$).

### Table A2.1: Corpus Diversity Rankings & Matched Baselines (`analysis/a2_matched_baselines.csv`)
Note: `SBERT/BGE Vendi` use `200` pooled docs (`10/batch`; `150` for `lb`/`ub`); `GPT-2 Vendi` uses mean-pooled non-padding GPT-2 last-layer hidden states (`200` docs; `150` for `lb`/`ub`); `Distinct-n` uses all `10,240` docs; `LDA H` uses `2,000` docs (`100/batch`).

| Corpus | $N$ | Task2Vec [95% Jackknife CI] | SBERT Vendi | BGE Vendi | GPT-2 Vendi | Distinct-1 | Distinct-2 | LDA $H$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `uspto` | 20 | `0.1609 [0.1597, 0.1621]` | 74.31 | 18.89 | 1.026 | 0.1244 | 0.5376 | 2.024 |
| `pubmed` | 20 | `0.1729 [0.1719, 0.1739]` | 89.93 | 16.71 | 1.026 | 0.1543 | 0.6328 | 1.888 |
| `uspto_pubmed_mix` | 20 | `0.1799 [0.1790, 0.1809]` | 92.71 | 19.76 | 1.030 | 0.1519 | 0.6141 | 1.994 |
| `wikitext103` | 20 | `0.2277 [0.2266, 0.2288]` | 101.80 | 32.14 | 1.039 | 0.2175 | 0.7110 | 2.134 |
| `fineweb_edu` | 20 | `0.2327 [0.2319, 0.2334]` | 106.64 | 28.64 | 1.027 | 0.1879 | 0.7007 | 2.010 |
| `c4` | 20 | `0.2392 [0.2380, 0.2403]` | 107.22 | 30.24 | 1.035 | 0.2006 | 0.7141 | 1.993 |
| `the_pile` | 20 | `0.2406 [0.2392, 0.2420]` | 117.70 | 29.30 | 1.070 | 0.1914 | 0.6631 | 2.363 |
| `dolma` (Dolmino) | 20 | `0.2410 [0.2400, 0.2420]` | 109.70 | 28.52 | 1.038 | 0.1900 | 0.6811 | 1.965 |
| `openwebtext` | 20 | `0.2411 [0.2393, 0.2429]` | 91.03 | 27.72 | 1.030 | 0.1906 | 0.6880 | 1.598 |
| `fineweb` | 20 | `0.2449 [0.2430, 0.2468]` | 104.66 | 29.19 | 1.030 | 0.1998 | 0.7175 | 1.840 |
| `slimpajama` | 20 | `0.2524 [0.2513, 0.2535]` | 109.86 | 31.04 | 1.052 | 0.2071 | 0.7228 | 2.184 |
| `lb` (single rand tok) | 15 | `0.1820 [0.1402, 0.2238]` | 1.00 | 1.00 | 1.000 | 0.0000 | 0.0000 | 0.000 |
| `ub` (uniform vocab) | 15 | `0.3739 [0.3735, 0.3743]` | 10.44 | 6.12 | 1.008 | 0.5591 | 1.0000 | 2.858 |

### Key Exp A2 Statistics (`analysis/a2_summary.json`)
- **Concatenation Gain (USPTO + PubMed vs. Components, $N=20$):**
  - `mix - uspto = +0.0190` (`se_jack = 0.00074`, bootstrap 95% CI `[0.0176, 0.0204]`, $p < 10^{-3}$).
  - `mix - pubmed = +0.0071` (`se_jack = 0.00068`, bootstrap 95% CI `[0.0058, 0.0083]`, $p < 10^{-3}$).
- **Cross-Metric Correlations vs. Task2Vec ($n=11$ real corpora):**
  - `bge_vendi_pool`: Pearson $r = 0.935$ ($p < 0.001$), Spearman $\rho = 0.518$ ($p = 0.102$), Kendall $\tau = 0.345$ ($p = 0.165$)
  - `distinct_1`: $r = 0.913$ ($p < 0.001$), $\rho = 0.618$ ($p = 0.043$), $\tau = 0.491$ ($p = 0.041$)
  - `distinct_2`: $r = 0.894$ ($p < 0.001$), $\rho = 0.736$ ($p = 0.010$), $\tau = 0.600$ ($p = 0.010$)
  - `sbert_vendi_pool`: $r = 0.820$ ($p = 0.002$), $\rho = 0.636$ ($p = 0.035$), $\tau = 0.564$ ($p = 0.017$)
  - `gpt2_emb_vendi_pool`: $r = 0.486$ ($p = 0.130$), $\rho = 0.518$ ($p = 0.102$), $\tau = 0.418$ ($p = 0.087$)
  - `lda_entropy`: $r = 0.083$ ($p = 0.807$), $\rho = -0.136$ ($p = 0.689$), $\tau = -0.127$ ($p = 0.648$)
- **Wall-Clock Time & Peak VRAM (`RTX A4000`, $N=20 \times 512$ real corpora):**
  - Task2Vec (`GPT-2`, 5 epochs, `10,240` docs): median **`1511.0s`** (~25.2 min, range `1484.2s–1535.1s` uncontended; `uspto = 3144.3s` under early GPU-0 sharing), peak VRAM **`3835.8 MB`**.
  - Baselines (median): `Distinct-n = 1.32s` (`10,240` docs), `SBERT = 4.48s` (`2,560` encoded docs), `GPT-2 emb = 5.34s` (`1,280` encoded docs), `LDA = 13.30s` (`2,000` docs), `BGE = 38.37s` (`2,560` encoded docs).
- **Seed-vs-Batch Variance Decomposition (seeds `{42, 43, 44}`, $N=15 \times 512$, holding cached batches fixed):**
  - `pubmed`: seed means `[0.1731, 0.1735, 0.1728]`, `seed_std = 0.00037` vs `batch_jackknife_se_N15 = 0.00060`.
  - `c4`: seed means `[0.2390, 0.2389, 0.2389]`, `seed_std = 0.00006` vs `batch_jackknife_se_N15 = 0.00065`.
  - `fineweb_edu`: all 3 seed means `[0.2329, 0.2326, 0.2336]`, `seed_std = 0.00052` vs `batch_jackknife_se_N15 = 0.00044` (`seed=42`; `seed=44` single-seed jackknife SE `0.00103`). Thus probe-adaptation/MC seed SD (`0.00006–0.00052`) is smaller than or comparable to single-seed batch-jackknife SE (`0.00044–0.00065`).
- **Lower-Bound (`lb`) Diagnostic (`outputs/a2/lb_diagnostic.json`, $N=10 \times 512$, GPT-2):**
  - `lb_rand_tok_ep5` (random rare token ID `41905`, 5 epochs): `0.1877 [0.0803, 0.2950]` (`se_jack = 0.0475`)
  - `lb_rand_tok_ep0` (0 adaptation epochs): `0.2126 [0.2064, 0.2188]`
  - `lb_common_the_ep5` (frequent token `" the"` ID `262`, 5 epochs): `0.1049 [0.0649, 0.1449]`
  - Shows GPT-2's elevated `lb` (`0.1820`) stems from rare-token pre-adaptation noise, whereas Pythia-160M converges to `0.0552 [0.0356, 0.0749]`.

---

## Exp A3: Batch-Construction Sensitivity Control (`COMPLETED`)
**Setup:** Exact same `10,240` cached documents (`5,120` USPTO + `5,120` PubMed, $N=20 \times 512$) grouped by 4 protocols (`analysis/a3_merged.json`).

| Batch Construction | Task2Vec [95% Jackknife CI] | Pair Std | Diff vs Uniform [95% Boot CI] | $p$-value (Wald / Boot) |
|---|---|---:|---|---|
| `uniform_interleaved` (50/50) | `0.1811 [0.1794, 0.1828]` | 0.0026 | `0.0000` (ref) | — |
| `length_sorted` | `0.2018 [0.1883, 0.2154]` | 0.0247 | `+0.0207 [0.0098, 0.0335]` | `0.0015 / 0.001` |
| `source_homogeneous` | `0.2264 [0.2234, 0.2295]` | 0.0568 | `+0.0453 [0.0319, 0.0506]` | `<1e-6 / <1e-3` |
| `semantic_clustered` (SBERT PC1) | `0.2435 [0.2364, 0.2506]` | 0.0582 | `+0.0624 [0.0493, 0.0712]` | `<1e-6 / <1e-3` |

Within `source_homogeneous`: within-USPTO `0.1610 [0.1600, 0.1621]`, within-PubMed `0.1728 [0.1715, 0.1741]`, cross-source pair mean `0.2800`. Standardizing random batch construction is essential for cross-corpus comparison.

---

## Exp A4: Synthetic GINC Falsification & Variety / Disparity / Balance Controls (`COMPLETED`)
**Setup:** $50$-symbol HMM grammar mixtures (`N=15 x 128` blocks) evaluated under both `doc_grouped` ($10{,}240$-token single-concept documents matching `main_ginc.py`) and `iid_seq` (i.i.d.\ per-sequence sampling) (`analysis/a4_merged.json`).

- **Document-Grouped (`doc_grouped`) Results:**
  - **Exact Duplication Invariance ($K=1..20$ copies of HMM 0):** `0.0291, 0.0288, 0.0283, 0.0285, 0.0285` (completely flat; passing falsification check).
  - **Variety ($K=1,2,5,10,20$ distinct HMMs):** `0.0283 -> 0.0359 -> 0.0497 -> 0.0537 -> 0.0437` ($r=0.481, \rho=0.700, \tau=0.600$). `Distinct-(1-4)` rises `0.1174 -> 0.2041` while staying flat (`0.1171–0.1181`) under duplication; SBERT Vendi (`1.25–1.31`) and LDA (`2.68–2.87`) do not resolve concepts.
  - **Disparity ($\varepsilon \in \{0.0, 0.25, 0.5, 1.0\}$, $K=5$):** `0.0284 -> 0.0314 -> 0.0314 -> 0.0431` ($r=0.948, \rho=1.000, \tau=1.000$).
  - **Balance Skew ($p \in \{0.50, 0.85, 0.99\}$, $K=2$):** `0.0368 -> 0.0336 -> 0.0283` ($r=-0.928, \rho=-1.000, \tau=-1.000$).
- **Sequence-Level i.i.d.\ (`iid_seq`) Contrast:** Remains flat near `0.029` across all $K \in [1, 20]$ (`0.0289 -> 0.0291`), directly demonstrating Law-of-Large-Numbers batch averaging under fine-grained mixing.

---

## Exp A5: Cross-Probe & Tokenizer Sensitivity (`COMPLETED`)
**Setup:** Identical $N=15 \times 512$ documents (`seed=42`) evaluated with `gpt2` (`124M`), `EleutherAI/pythia-160m`, and `Qwen/Qwen2.5-0.5B` (`494M`, `151,936`-vocab, `bfloat16`, `micro_bs=8`) (`analysis/a5_merged.json`).

| Corpus ($N=15 \times 512$) | GPT-2 (`124M`) | Pythia-160M | Qwen2.5-0.5B (`494M`) |
|---|---|---|---|
| `uspto` | `0.1605 [0.1595, 0.1614]` | `0.1437 [0.1368, 0.1507]` | `0.0631 [0.0619, 0.0644]` |
| `pubmed` | `0.1731 [0.1718, 0.1744]` | `0.1543 [0.1508, 0.1577]` | `0.0663 [0.0657, 0.0669]` |
| `uspto_pubmed_mix` | `0.1805 [0.1795, 0.1816]` | `0.1688 [0.1644, 0.1732]` | `0.0704 [0.0694, 0.0715]` |
| `wikitext103` | `0.2272 [0.2258, 0.2287]` | `0.1868 [0.1631, 0.2106]` | `0.0865 [0.0848, 0.0882]` |
| `fineweb_edu` | `0.2329 [0.2319, 0.2338]` | `0.2048 [0.1950, 0.2145]` | `0.1133 [0.1090, 0.1175]` |
| `c4` | `0.2390 [0.2376, 0.2404]` | `0.2530 [0.1768, 0.3292]` | `0.1118 [0.1089, 0.1147]` |
| `openwebtext` | `0.2412 [0.2388, 0.2436]` | `0.2145 [0.1664, 0.2625]` | `0.1061 [0.0960, 0.1162]` |
| `fineweb` | `0.2453 [0.2428, 0.2478]` | `0.2035 [0.1935, 0.2134]` | `0.1202 [0.1137, 0.1267]` |

- **Cross-Probe Correlations (`n=8` real corpora):**
  - `gpt2` vs `Qwen2.5-0.5B`: $r = 0.948$ ($p = 0.0003$), $\rho = 0.905$ ($p = 0.0020$), $\tau = 0.786$ ($p = 0.0055$)
  - `gpt2` vs `pythia-160m`: $r = 0.872$ ($p = 0.0048$), $\rho = 0.833$ ($p = 0.0102$), $\tau = 0.714$ ($p = 0.0141$)
  - `pythia-160m` vs `Qwen2.5-0.5B`: $r = 0.862$ ($p = 0.0059$), $\rho = 0.786$ ($p = 0.0208$), $\tau = 0.643$ ($p = 0.0312$)

---

## Exp A6: Domain-Stratified MMLU Validation Slices & Checkpoint Forensics (`COMPLETED`)
**Setup:** Evaluated `20` HF `UDACA/` GPT-2 checkpoints on `4` balanced `250`-question MMLU test slices (`MED`, `LAW_BUS`, `STEM`, `HUMANITIES`) and hashed token embeddings (`wte`) (`analysis/a6_merged.json`).

- **Balanced Macro-CE Results:**
  - `51M-557M`: `Mix 4.9906 < USPTO 5.1123 < PubMed 5.5285` (MED: `4.484 < 4.735 < 4.816`)
  - `51M-1.31B`: `Mix 4.9465 < USPTO 5.1050 < PubMed 5.5812` (MED: `4.457 < 4.768 < 4.904`)
  - `117M-2.2B`: `Mix 4.3281 < USPTO 4.4881 < PubMed 5.1088` (MED: `3.800 < 4.109 < 4.475`)
  - `345M-2.2B`: `Mix 4.1066 < USPTO 4.2202 < PubMed 4.9335` (MED: `3.545 < 3.789 < 4.292`)
  - `1.5B-180M`: `Mix 4.9960 < USPTO 5.2265 < PubMed 5.4770` (MED: `4.423 < 4.785 < 4.766`)
  - **5 / 5 non-duplicate complete triplets** achieve lowest balanced macro-CE AND lowest Medical CE under `Mix`.
- **Weight-Integrity Forensics (`wte_sha256_prefix`):**
  - `UDACA/gpt2-204M-USPTOandPubMedAbs` (`203,668,480` params, `wte_sha256 = 5e18ed7ebef4bc90`, macro-CE `4.5184`) is byte-identical in `wte` to `UDACA/gpt2-204M-USPTO`.
  - `UDACA/gpt2-810M-2.2B-USPTOAndPubMedAbs` (`124,439,808` params, `wte_sha256 = 4f9287db3444916a`, macro-CE `4.4881`) is byte-identical in `wte` to `UDACA/gpt2-117M-2.2B-USPTO`.
  - Both anomalous HF mix artifacts are transparently documented and excluded from authentic mixture counts.
