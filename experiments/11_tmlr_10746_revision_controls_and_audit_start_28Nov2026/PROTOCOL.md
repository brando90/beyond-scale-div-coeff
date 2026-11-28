# Experiment 11 Measurement Contract & Execution Protocol

**Experiment folder:** `experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/`
**Target Paper:** *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* (TMLR submission #10746, OpenReview forum `https://openreview.net/forum?id=3ndFgcqAic`), synced with `paper_latex/DMLR_2026_BeyondScale/`.
**Start Date:** 11-28-2026

## 1. Measurement Contract (Locked Before Scaling GPU Runs)

### Core Diversity Coefficient (`Task2Vec` Fisher Probe)
- **Batch sampling protocol:** Uniformly shuffle the data stream/pool ONCE with fixed seed `42` (`buffer_size=500_000` for streaming corpora), then draw **sequential disjoint batches** of size `B = 512` sequences padded/truncated to `max_seq_length = 128` tokens. (Fixes the constant-seed batch-repetition bug in `src/diversity/div_coeff.py:51` where `.shuffle(seed=seed).take(B)` inside the batch loop returned the exact same batch on every step.)
- **Sample sizes (Locked 11:26 PST post-calibration):**
  - **Exp A2 (Matched-batch corpus comparison + baselines + timing):** `N = 20` disjoint batches × `batch_size = 512` (`10,240` docs/corpus, `190` pairs, `df = 19`) across 11 real/mixed corpora (`uspto`, `pubmed`, `uspto_pubmed_mix`, `wikitext103`, `openwebtext`, `c4`, `the_pile`, `fineweb`, `fineweb_edu`, `dolma` [`allenai/dolmino-mix-1124`], `slimpajama` [`DKYoon/SlimPajama-6B`]), plus `N = 15 x 512` for synthetic `lb` and `ub` (plus common-token vs random-token `lb` diagnostic).
  - **Exp A2-seed (Variance decomposition):** 3 independent head-adaptation & Monte Carlo seeds (`42, 43, 44`) on identical `N = 15` cached batches (`bs = 512`) for `pubmed`, `c4`, and (if H200 available) `fineweb_edu`.
  - **Exp A3 (Same-data batch-construction control):** Identical `10,240` documents (`5,120` USPTO + `5,120` PubMed), `N = 20` batches × `512` sequences (`max_len = 128`), compared across 4 groupings: `uniform_interleaved`, `source_homogeneous`, `length_sorted`, `semantic_clustered`.
  - **Exp A4 (GINC duplicated-concept falsification & variety/balance/disparity):** `N = 15` disjoint batches × `128` sequences (`max_len = 128`) across 17 conditions: (1) variety $K \in \{1, 2, 5, 10, 20\}$, (2) exact duplication $K \in \{1, 2, 5, 10, 20\}$ copies of HMM 0, (3) disparity $\epsilon \in \{0.0, 0.25, 0.5, 1.0\}$ with $K=5$, (4) balance skew $p \in \{0.5, 0.85, 0.99\}$ with $K=2$.
  - **Exp A5 (Modern probe & tokenizer sensitivity):** Across 8 real corpora (`uspto`, `pubmed`, `uspto_pubmed_mix`, `wikitext103`, `openwebtext`, `c4`, `fineweb`, `fineweb_edu`) + `lb`/`ub`: `gpt2` (from A2), `EleutherAI/pythia-160m` (`N = 15–20 x 512` on H200, or `N=15 x 256` fallback on A4000), and `Qwen/Qwen2.5-0.5B` (`bf16` weights, `fp32` Fisher accumulators; `N = 15 x 512` on H200 or `N=12 x 256` fallback on A4000 matched with `gpt2` at same `(N, bs)`).
  - **Exp A6 (Balanced MMLU domain-slice CE & corrupt checkpoint check):** Evaluate authentic `UDACA/` GPT-2 triplets on 4 balanced validation slices from `cais/mmlu` (`MED`, `LAW_BUS`, `STEM`, `HUMANITIES`, `250` items/slice) + weight forensics on `gpt2-204M-USPTOandPubMedAbs` and `gpt2-810M-2.2B-USPTOAndPubMedAbs`.

### Exact Task2Vec & Statistical Uncertainty Definitions
- **Head adaptation:** Per-batch `deepcopy` of pretrained probe weights; optimize ONLY the LM output head (`lm_head` or `embed_out`) for `epochs = 5` using AdamW (`lr = 5e-5`, `eps = 1e-8`, `wd = 1e-4`, micro-batch size `8`, `ignore_index = tokenizer.pad_token_id`).
- **Diagonal FIM:** `epochs = 1` Monte Carlo Fisher (`y ~ p_w(y|x)` via tokenwise multinomial sampling, micro-batch `8`), filterwise mean over all modules with `weight.grad2_acc` **excluding** the LM output head.
- **Pairwise distance:** Normalized-Fisher cosine distance `d(h_i, h_j) = cosine(h_i / (h_i + h_j + 1e-8), h_j / (h_i + h_j + 1e-8))`.
- **Uncertainty quantification (resampling unit = independent batch `b_1, ..., b_N`):**
  - Degree-2 U-statistic point estimate: $\hat{\mu} = \frac{2}{N(N-1)} \sum_{i < j} D_{ij}$.
  - Leave-one-batch-out jackknife 95% CI: $\hat{\mu} \pm t_{N-1, 0.975} \cdot \mathrm{SE}_{\mathrm{jack}}$.
  - Batch-level bootstrap 95% CI (`n_boot = 2000`, resampling $N$ batch indices with replacement, off-diagonal mean $(a \neq b)$) + two-sample difference CIs and two-sided $p$-values.
- **Matched-batch baselines:** SBERT (`sentence-transformers/all-MiniLM-L6-v2`) & BGE (`BAAI/bge-base-en-v1.5`) & GPT-2 hidden states (mean cosine distance, Vendi Score $q=1$ via eigenvalues of normalized cosine Gram matrix $K/n$, Rényi Kernel Entropy $q=2$ via $-\log \mathrm{tr}((K/n)^2)$), Distinct-1/2/3/4 & token entropy, and 20-topic LDA entropy.

## 2. Smoke Test Gate (Must Pass Before Full GPU Sweeps)
1. Zero batch overlap confirmed across all `N` batches in unit test + smoke script.
2. Fixed Task2Vec yields `LB < PubMed/USPTO < Web(C4/FineWeb) < UB` on `N=5` batches x `bs=64` (NO collapsed `~0.129` scores).
3. All target HuggingFace datasets stream without auth errors and all candidate probes fit in 16 GB RTX A4000 VRAM without OOM or NaN.
