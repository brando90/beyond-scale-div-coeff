# Pre-Registration — Experiment 17: Cross-Probe & Weight-Tying Fisher Anatomy, 0-Epoch Frozen-Probe Ablation, and Non-Lexical Curvature Regimes (12-29-2026)

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/PREREG.md>

**TLDR:** Locked pre-registration (`forecasts_exist_at_freeze: false`, committed to `origin/main` before any Experiment 17 Fisher matrix is computed) testing six primary hypotheses (`H17-A1`..`H17-C2`, Holm–Bonferroni $\alpha = 0.05$) across four causal LM probe configurations (`gpt2`, `gpt2_untied`, `EleutherAI/pythia-160m`, `Qwen/Qwen2.5-0.5B`), `0`-epoch vs. `5`-epoch head adaptation (`13` corpora), zero-lexical-XOR synthetic Hidden Markov Model grammars (`GINC`, `17` conditions), and fixed-corpus batching / cross-domain curvature (`4` groupings on identical `10,240` documents).

- **Date:** `12-29-2026` (As of `12-29-2026 19:25 CST`)
- **Project / Paper:** *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* (Transactions on Machine Learning Research, TMLR submission `#10746`, OpenReview [`3ndFgcqAic`](https://openreview.net/forum?id=3ndFgcqAic); workshop precursor at Data-centric Machine Learning Research, DMLR @ ICLR 2024, `arXiv:2306.13840`)
- **Experiment Folder:** `experiments/17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/`
- **Data-Existence Attestation at Freeze:** `forecasts_exist_at_freeze: false` — Zero Experiment 17 GPU runs or Hessian decompositions have been executed prior to committing this `PREREG.md`, `run_exp17_gpu.py`, and `analyze_and_plot_exp17.py` to `origin/main`.
- **Budget:** `$0.00` paid API spend (runs strictly on free cluster NVIDIA RTX A4000 GPUs on Stanford Network Analysis Project `mercury2`).

---

## 1. Scientific Motivation & Gap Closed Beyond Experiment 16 (`7b80a13`)

Experiment 16 (`experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/`) decomposed `51` saved **GPT-2 (`5`-epoch, weight-tied)** Fisher matrices from Experiments 11, 14, and 15, showing that `transformer.wte` supplies `94.9%–96.7%` of full GPT-2 Task2Vec (`70.6%–76.0%` strictly disjoint batch-pair XOR). Independent Senior Area Chair review (`QA_codex_personal_12-28-2026.md` `M6` & `Section 7`) and TMLR reviewers (`Scgf`, `816e`, `4H4L`) left three decisive empirical questions open:

1. **Cross-Probe & Weight-Tying Generalization (`Arm A`, resolving Codex `M6` & `Scgf #6` / `4H4L #1`):** In `GPT-2`, `lm_head.weight` and `transformer.wte.weight` share the exact same parameter tensor (`tie_word_embeddings=True`), so `5`-epoch head adaptation updates `wte` and `wte.grad2_acc` sums both sparse input-token lookup gradients and dense output-head softmax gradients. Does token-embedding dominance persist in **natively untied** probes (`EleutherAI/pythia-160m`, where `gpt_neox.embed_in` is strictly separate from `embed_out`), **explicitly untied GPT-2** (`gpt2_untied`, cloning `wte.weight` into an independent `lm_head.weight`), and **large-vocabulary modern tied probes** (`Qwen/Qwen2.5-0.5B`, `151,936` vocabulary rows + `348,032` block filters), and does exact active-support decomposition empirically explain `Qwen2.5-0.5B`'s `~2.36×` lower scale without unverified conjecture?
2. **`0`-Epoch Frozen-Probe vs. `5`-Epoch Head-Adaptation Cost-Accuracy Trade-Off (`Arm B`, resolving `Section 2.3` & Reviewer `816e #2`):** Five-epoch LM-head adaptation accounts for `80.7%` (`1,219.6 s` of `1,511.0 s`) of GPT-2 Task2Vec runtime, while `Section 2.3` notes it was unknown whether Task2Vec's corpus rankings hold without head fine-tuning (`epochs=0`, `skip_head_finetune=True`). Does `0`-epoch frozen-probe Monte Carlo Fisher preserve both full Task2Vec and non-embedding (`BLOCKS_ONLY`) corpus rankings across all `11` real corpora (`+ LB, UB`) at a `~4–5×` wall-clock speedup, and how does it interact with weight tying (`2×2` `{tied, untied} × {0-epoch, 5-epoch}` factorial on GPT-2)?
3. **Non-Lexical Fisher Curvature Regimes (`Arm C`, resolving Reviewer `4H4L #2, #4` & Codex `Section 7`):** When lexical support XOR is strictly zero (`C1`: `50`-symbol `GINC` Hidden Markov Model mixtures where every $128 \times 128$ batch contains all `50` symbols so input-token XOR $= 0$) or when the underlying `10,240` documents are held 100% identical across batch groupings (`C2`: `USPTO+PubMed` `uniform_interleaved`, `length_sorted`, `source_homogeneous`, `semantic_clustered`), does non-embedding Transformer-block curvature (`BLOCKS_ONLY`, `83,712` filters) carry statistically significant task-structure and cross-domain diversity signal that uniform `50/50` interleaving averages away?

---

## 2. Locked Experimental Protocol, Models, Datasets & Coordinate Partitions

### 2.1 Probe Architectures & Exact Filter Partitions (`extract_embedding` excluding output head)

| Probe Tag | HuggingFace Model ID | Precision (Weights / Fisher Acc.) | Weight Tying (`emb is head`) | Token Emb. Filters (`n_emb`) | Pos. Emb. Filters (`n_pos`) | Non-Emb. Block Filters (`n_blk`) | Total Filters ($P$) |
|---|---|---|---:|---:|---:|---:|---:|
| `gpt2` | `gpt2` (`124M`) | `float32` / `float32` | `True` (tied) | `50,257` (`transformer.wte`) | `1,024` (`transformer.wpe`) | `83,712` (`12` blocks + `ln_f`) | `134,993` |
| `gpt2_untied` | `gpt2` (`lm_head.weight` cloned, `tie_word_embeddings=False`) | `float32` / `float32` | `False` (untied) | `50,257` (`transformer.wte`) | `1,024` (`transformer.wpe`) | `83,712` (`12` blocks + `ln_f`) | `134,993` |
| `pythia160m` | `EleutherAI/pythia-160m` (`160M`) | `float32` / `float32` | `False` (natively untied) | `50,304` (`gpt_neox.embed_in`) | `0` (RoPE) | `102,144` (`12` blocks + `final_layer_norm`) | `152,448` |
| `qwen25_0p5b` | `Qwen/Qwen2.5-0.5B` (`494M`) | `bfloat16` / `float32` | `True` (natively tied) | `151,936` (`model.embed_tokens`) | `0` (RoPE) | `348,032` (`24` blocks + `norm`) | `499,968` |
| `gpt2_ginc51` | `gpt2` (`resize_token_embeddings(51)`) | `float32` / `float32` | `True` (tied) | `51` (`transformer.wte`) | `1,024` (`transformer.wpe`) | `83,712` (`12` blocks + `ln_f`) | `84,787` |

### 2.2 Fixed Inference, Adaptation, & Monte Carlo Fisher Hyperparameters
- **Disjoint batch caching:** `smoke_and_cache_batches.py` with `seed=42`, `num_batches=20`, `batch_size=512`, `max_len=128`, `buffer_size=100000`, producing `13` cached JSON files (`11` real corpora: `uspto`, `pubmed`, `uspto_pubmed_mix`, `wikitext103`, `fineweb_edu`, `c4`, `the_pile`, `dolma`, `openwebtext`, `fineweb`, `slimpajama`, plus synthetic `lb` and `ub`), pinned by SHA-256 manifest before running probes.
- **Task2Vec adaptation & Fisher settings:** `deepcopy` per batch $b \in \{0, \dots, N-1\}$; per-batch seed `42 + b`; `micro_batch_size = 8`; sequence truncation/padding `max_length = 128`; AdamW (`lr = 5e-5`, `eps = 1e-8`, `weight_decay = 1e-4`, optimizing `lm_head` parameters only) for `epochs = 5` (adapted) or `epochs = 0` (`skip_head_finetune=True`, frozen probe); `1` epoch autoregressive Monte Carlo Fisher (`legacy_shift_mc_targets = False`, aligned positions with padding masked via `ignore_index = pad_token_id`); symmetric pair normalization $\epsilon = 10^{-8}$.
- **Batch counts ($N$):**
  - `Arm A` (4 probes $\times$ `{epochs=5, epochs=0}` across the `8` Table-3 shared real corpora `uspto, pubmed, uspto_pubmed_mix, wikitext103, fineweb_edu, c4, openwebtext, fineweb` + `lb, ub`): matched $N = 15 \times 512$ (`105` pairs/run).
  - `Arm B` (`gpt2` `{epochs=5, epochs=0}` across all `11` Table-2 real corpora + `lb, ub`): $N = 20 \times 512$ (`190` pairs/run) for the `11` real corpora and $N = 15 \times 512$ (`105` pairs/run) for `lb, ub` (with $H[:15]$ slices also exported for exact $N=15$ `Arm A` parity).
  - `Arm C1` (`GINC` zero-XOR synthetic HMM mixtures, `doc_grouped`, `10,240`-token single-concept documents chunked into `128`-token sequences, `seed=42`, `epochs=5`): $N = 15 \times 128$ across all `17` `Exp 11 A4` conditions (`variety` $K \in \{1,2,5,10,20\}$, `duplication` $K \in \{1,2,5,10,20\}$, `disparity` $\varepsilon \in \{0.0, 0.25, 0.5, 1.0\}$, `balance` $p \in \{0.50, 0.85, 0.99\}$).
  - `Arm C2` (`Fixed-Corpus Batching Control`, exact same `5,120` USPTO + `5,120` PubMed = `10,240` cached documents, `seed=42`, `epochs=5`, `gpt2`): $N = 20 \times 512$ across `uniform_interleaved`, `length_sorted`, `source_homogeneous` (`10` pure USPTO + `10` pure PubMed batches), and `semantic_clustered` (sorted along PC1 of normalized mean-pooled `sentence-transformers/all-MiniLM-L6-v2` embeddings).

---

## 3. Pre-Registered Primary Hypotheses, Statistical Tests & Holm–Bonferroni Correction

All six primary tests (`M = 6`) are evaluated two-sided and adjusted simultaneously via the **Holm–Bonferroni step-down procedure** controlling family-wise error rate (FWER) at $\alpha = 0.05$:

1. **`H17-A1` (Cross-Probe & Untied Token-Embedding Dominance):**
   - *Metric & Test:* Additive token-embedding share $\text{emb\_pct}_{m,c} = 100 \times C_{\mathrm{emb}}(m,c) / \widehat{\mathrm{div}}(m,c)$ across the $n = 8$ shared real corpora (`epochs=5`, $N = 15$) for the three non-reference probe configurations $m \in \{\texttt{gpt2\_untied}, \texttt{pythia160m}, \texttt{qwen25\_0p5b}\}$. For each probe $m$, compute a two-sided one-sample Student $t_7$ test against the null boundary $\mu_0 = 75.0\%$; define the family summary test statistic $T_{\mathrm{A1}} = \min_{m} t_{7,m}$ with raw $p_{\mathrm{A1}} = \max_{m} p_m$ (intersection-union dominance: every probe must exceed $75.0\%$ mean share with $p_{\mathrm{Holm}} < 0.05$ even at the weakest probe).
   - *Decision rule:* `CONFIRMED` iff all `4/4` probes have mean real-corpus `emb_pct > 75.0%` and $p_{\mathrm{Holm}}(\mathrm{A1}) < 0.05$.

2. **`H17-A2` (Universal Cross-Probe `BLOCKS_ONLY` Uniform-Noise Rejection):**
   - *Metric & Test:* Non-embedding renormalized Task2Vec score $\widehat{\mathrm{div}}_{\mathrm{blocks}}(m, c)$ (`83,712` / `102,144` / `348,032` block filters, `epochs=5`, $N = 15$). For each of the `4` probes $m$, identify the minimum real-corpus `BLOCKS_ONLY` score $c^*_m = \arg\min_{c \in \mathrm{real}_8} \widehat{\mathrm{div}}_{\mathrm{blocks}}(m, c)$ and test $\Delta_m = \widehat{\mathrm{div}}_{\mathrm{blocks}}(m, c^*_m) - \widehat{\mathrm{div}}_{\mathrm{blocks}}(m, \texttt{ub})$ via a two-sided two-sample U-statistic batch-jackknife Welch $t$-test ($H_0: \Delta_m = 0$). Define $p_{\mathrm{A2}} = \max_{m \in \{1..4\}} p_m$ (strictest worst-case probe margin).
   - *Decision rule:* `CONFIRMED` iff $\widehat{\mathrm{div}}_{\mathrm{blocks}}(m, \texttt{ub}) < \min_{c \in \mathrm{real}_8} \widehat{\mathrm{div}}_{\mathrm{blocks}}(m, c)$ holds in **all `4/4` probes** with $p_{\mathrm{Holm}}(\mathrm{A2}) < 0.05$, and all three cross-probe real-corpus `BLOCKS_ONLY` Spearman rank correlations (`gpt2`, `pythia160m`, `qwen25_0p5b`) are positive ($\rho > 0.60$).

3. **`H17-B1` (`0`-Epoch Frozen-Probe vs. `5`-Epoch Head-Adapted Full Task2Vec Rank Equivalence & Speedup):**
   - *Metric & Test:* Across all $n = 11$ real corpora on `gpt2` ($N = 20 \times 512$), compute exact two-sided Spearman rank correlation $\rho(\widehat{\mathrm{div}}_{0\text{ep}}, \widehat{\mathrm{div}}_{5\text{ep}})$ ($p_{\mathrm{B1}}$ from exact permutation distribution over $11!$ orderings / `scipy.stats.spearmanr` two-sided $t_9$ cross-checked by $B = 50{,}000$ exact permutations, using the conservative larger of the two $p$-values), plus Pearson $r$, Kendall $\tau$, $\mathrm{ICC}(A,1)$, MAE, mean bias (`0ep - 5ep`), and median wall-clock speedup ratio $\mathrm{median}_c(t_{5\text{ep},c}) / \mathrm{median}_c(t_{0\text{ep},c})$.
   - *Decision rule:* `CONFIRMED` iff $\rho \ge 0.95$, $p_{\mathrm{Holm}}(\mathrm{B1}) < 0.05$, and median runtime speedup $\ge 3.5\times$.

4. **`H17-B2` (`0`-Epoch Frozen-Probe vs. `5`-Epoch Head-Adapted `BLOCKS_ONLY` Rank Consistency):**
   - *Metric & Test:* Across all $n = 11$ real corpora on `gpt2` ($N = 20 \times 512$), test two-sided Spearman rank correlation $\rho(\widehat{\mathrm{div}}_{\mathrm{blocks},0\text{ep}}, \widehat{\mathrm{div}}_{\mathrm{blocks},5\text{ep}})$ ($p_{\mathrm{B2}}$ computed identically via conservative max of $t_9$ and $B = 50{,}000$ permutation $p$-value), and check whether `0`-epoch `BLOCKS_ONLY` also keeps `UB` strictly below all `11` real corpora.
   - *Decision rule:* `CONFIRMED` iff $\rho \ge 0.85$, $p_{\mathrm{Holm}}(\mathrm{B2}) < 0.05$, and $\widehat{\mathrm{div}}_{\mathrm{blocks},0\text{ep}}(\texttt{ub}) < \min_{c \in \mathrm{real}_{11}} \widehat{\mathrm{div}}_{\mathrm{blocks},0\text{ep}}(c)$.

5. **`H17-C1` (Zero-Lexical-XOR Synthetic Grammar Regime — `GINC` `BLOCKS_ONLY` Structural Detection & Duplication Falsification):**
   - *Metric & Test:* On `doc_grouped` `GINC` ($N = 15 \times 128$, `50` symbols), first verify deterministically that mean batch-pair input-token XOR $= 0.0$ across all `17` conditions, then test whether `BLOCKS_ONLY` (`83,712` non-embedding filters) detects latent concept variety between $K = 10$ distinct HMM concepts (`variety_K10`) and $K = 1$ concept (`variety_K1`) via a two-sided two-sample U-statistic batch-jackknife Welch $t$-test on $\Delta_{\mathrm{blocks}}(K{=}10 - K{=}1)$ ($p_{\mathrm{C1}}$), while checking exact duplication invariance ($95\%$ Welch $t$-CI for $\Delta_{\mathrm{blocks}}(\texttt{dup\_K20} - \texttt{dup\_K1})$ contains $0$).
   - *Decision rule:* `CONFIRMED` iff input-token XOR $= 0.0$ across all `17` conditions, $\Delta_{\mathrm{blocks}}(K{=}10 - K{=}1) > 0$ with $p_{\mathrm{Holm}}(\mathrm{C1}) < 0.05$, and the `95%` CI of $\Delta_{\mathrm{blocks}}(\texttt{dup\_K20} - \texttt{dup\_K1})$ includes $0$.

6. **`H17-C2` (Fixed-Corpus Cross-Domain `BLOCKS_ONLY` Curvature via Exact $\binom{20}{10}$ Batch-Permutation Test):**
   - *Metric & Test:* Within the `source_homogeneous` fixed-corpus batching run (`10` disjoint pure-USPTO batches $A$ + `10` disjoint pure-PubMed batches $B$ = `20` disjoint batches covering the exact same `10,240` documents as `uniform_interleaved`), define the cross-versus-within `BLOCKS_ONLY` test statistic
     $$T_{\mathrm{obs}} = \bar{D}_{\mathrm{blocks,cross}}(A, B) - \bar{D}_{\mathrm{blocks,within}}(A, B),$$
     where $\bar{D}_{\mathrm{blocks,cross}} = \frac{1}{100}\sum_{i \in A, j \in B} D_{\mathrm{blocks},ij}$ and $\bar{D}_{\mathrm{blocks,within}} = \frac{1}{90}\left(\sum_{i<j \in A} D_{\mathrm{blocks},ij} + \sum_{i<j \in B} D_{\mathrm{blocks},ij}\right)$. Enumerate **all $\binom{20}{10} = 184{,}756$ partitions** (`92,378` unique unordered `10`–`10` splits) of the `20` batches to obtain the **exact finite-sample two-sided permutation $p$-value** $p_{\mathrm{C2}} = \frac{1}{\binom{20}{10}}\sum_{(A',B')} \mathbf{1}[|T(A',B')| \ge |T_{\mathrm{obs}}|]$.
   - *Decision rule:* `CONFIRMED` iff $T_{\mathrm{obs}} > 0$, $\bar{D}_{\mathrm{blocks,cross}}(A,B) > \max(\bar{D}_{\mathrm{blocks}}(A), \bar{D}_{\mathrm{blocks}}(B))$, $\widehat{\mathrm{div}}_{\mathrm{blocks}}(\texttt{semantic\_clustered}) > \widehat{\mathrm{div}}_{\mathrm{blocks}}(\texttt{uniform\_interleaved})$, and $p_{\mathrm{Holm}}(\mathrm{C2}) < 0.05$.

### Secondary / Diagnostic Analyses (Labeled Descriptive, Outside Confirmatory FWER Gate)
- Exact `2×2` `{tied, untied} × {0-epoch, 5-epoch}` GPT-2 factorial across the `8` shared real corpora + `lb, ub`, verifying `non_input_active_emb_rows == 0` (`100.00%` input-prefix subset) on untied probes (`gpt2_untied` and `pythia160m`) vs. `~10%` output-head softmax spillover on tied probes (`gpt2` and `qwen25_0p5b`).
- Parameter-free architecture closed-form $f_{\mathrm{XOR,arch}}^{(m)}$ (using exact $P_{\mathrm{blk}}^{(m)} \in \{83{,}712;\;102{,}144;\;348{,}032\}$) and pair-active $f_{\mathrm{XOR,act}}^{(m)}$ across all `4` probes, testing whether measured $|S_i \triangle S_j|$ and $P_{\mathrm{blk,act}}^{(m)}$ quantitatively predict the `~2.36×` `GPT-2 / Qwen2.5-0.5B` scale ratio in Table 3.
- Complete `4`-grouping decomposition (`uniform_interleaved`, `length_sorted`, `source_homogeneous`, `semantic_clustered`) on the identical `10,240` `USPTO+PubMed` documents and full `17`-condition `GINC` additive share curves (`wte_xor`, `wte_both`, `wpe`, `blocks`).

---

## 4. Ready-to-Paste Anonymous OSF / AsPredicted Pre-Registration Draft (Double-Blind)

```text
Title: Cross-Probe Layer-Wise Fisher Anatomy, Frozen-Probe Head-Adaptation Ablation, and Non-Lexical Curvature Regimes of the Task2Vec Diversity Coefficient

1. Have any data been collected for this study already?
No — zero Fisher Information Matrix (FIM) decompositions for these four cross-probe/weight-tying configurations, 0-epoch frozen-probe runs, GINC Hessian decompositions, or fixed-corpus batching Hessian decompositions have been computed prior to locking this pre-registration.

2. What's the main question being asked or hypothesis being tested?
We test six pre-registered hypotheses (Holm-Bonferroni FWER alpha = 0.05 across M = 6 two-sided tests):
(H1) Token-embedding dominance (> 75% additive share of normalized-Fisher cosine distance across 8 real language corpora) holds across weight-tied GPT-2 (124M), explicitly untied GPT-2 (124M), natively untied Pythia-160M (160M), and modern large-vocabulary tied Qwen2.5-0.5B (494M).
(H2) Excluding token/positional embeddings (BLOCKS_ONLY) places uniform random token noise (UB) strictly below every real corpus across all 4/4 probe configurations while preserving positive cross-probe real-corpus rank correlations.
(H3) Skipping 5-epoch LM-head fine-tuning (0-epoch frozen-probe Monte Carlo Fisher) preserves 5-epoch full Task2Vec rankings across 11 real pre-training corpora (Spearman rho >= 0.95) at >= 3.5x median wall-clock speedup.
(H4) 0-epoch frozen-probe BLOCKS_ONLY preserves 5-epoch BLOCKS_ONLY real-corpus rankings (Spearman rho >= 0.85) while keeping UB strictly below all 11 real corpora.
(H5) In a 50-symbol synthetic Hidden Markov Model grammar benchmark (GINC, N = 15 x 128 document-grouped sequences) where batch-pair lexical input-token XOR is identically zero, BLOCKS_ONLY significantly detects latent concept variety (K = 10 vs K = 1) while remaining invariant under exact concept duplication (K = 20 vs K = 1).
(H6) On 20 disjoint batches of 512 documents (10 pure patent batches + 10 pure biomedical batches covering 10,240 fixed documents), an exact (20 choose 10) = 184,756 batch-label permutation test shows cross-domain BLOCKS_ONLY distance significantly exceeds within-domain BLOCKS_ONLY distance.

3. Describe the key dependent variable(s) specifying how they will be measured.
Exact additive coordinate shares C_emb, C_pos, C_blocks satisfying d_cos(u, v) = 0.5 * sum_k (u_hat_k - v_hat_k)^2 = C_emb + C_pos + C_blocks (with symmetric pair normalization u = h_i / (h_i + h_j + 1e-8)), renormalized BLOCKS_ONLY U-statistic cosine distance over non-embedding Transformer filters, and median per-corpus GPU wall-clock runtime.

4. How many and which conditions will participants/items be assigned to?
Deterministic seed=42 disjoint batches (max_length=128, micro_batch=8, aligned Monte Carlo Fisher targets): (A) 4 probes x {5-epoch, 0-epoch} x 10 datasets (8 real corpora + LB + UB, N = 15 x 512); (B) GPT-2 x {5-epoch, 0-epoch} x 13 datasets (11 real corpora at N = 20 x 512 + LB, UB at N = 15 x 512); (C1) 17 GINC grammar conditions (N = 15 x 128); (C2) 4 batch-grouping conditions on identical 10,240 documents (N = 20 x 512).

5. Specify exactly which analyses you will conduct to examine the main question/hypothesis.
(H1) Intersection-union one-sample two-sided t_7 tests vs 75.0% across the non-reference probes; (H2) Two-sample U-statistic batch-jackknife Welch t-tests comparing min(real_8) vs UB per probe; (H3, H4) Conservative two-sided Spearman rank tests (max of Student-t_9 and 50,000-permutation p-value) across n = 11 real corpora; (H5) Two-sample U-statistic batch-jackknife Welch t-test on GINC variety K=10 vs K=1 plus 95% CI check on duplication K=20 vs K=1; (H6) Exact enumeration of all (20 choose 10) = 184,756 partitions on the 20x20 BLOCKS_ONLY distance matrix; step-down Holm-Bonferroni correction across all 6 primary p-values at alpha = 0.05.

6. Describe exactly how outliers will be defined and handled, and your rule for terminating data collection.
No observations or corpora are excluded. Sample sizes (N = 20 or N = 15 batches; n = 11 or n = 8 real corpora; 17 GINC conditions; 4 batch groupings) are fixed in advance.

7. Sample size justification.
Matches the exact corpus grids and batch counts of the parent study's matched-baseline (11 corpora, N = 20 x 512), cross-probe (8 corpora, N = 15 x 512), GINC (17 conditions, N = 15 x 128), and batch-grouping (4 conditions, N = 20 x 512) tables; (20 choose 10) = 184,756 exact permutations yield minimum two-sided resolution p = 2 / 184,756 = 1.08e-5.

8. Anything else you would like to pre-register?
Secondary diagnostics (2x2 {tied, untied} x {0-epoch, 5-epoch} factorial, active Fisher support vs input-prefix token overlap, parameter-free closed-form f_XOR scale decomposition across probes, and 4-grouping batch-construction curves) are explicitly designated descriptive/exploratory outside the 6-test confirmatory gate.
```

---

## 5. Accurate Venue / ICML 2027 Pre-Registration & P-Hacking Form Disclosure

- **True Venue Status:** This paper is an active revision under review at **Transactions on Machine Learning Research (TMLR `#10746`, OpenReview `3ndFgcqAic`)** (not submitted to ICML 2027; dual submission is prohibited while active at TMLR).
- **If an ICML-style Pre-Registration / Statistical Rigor Form Answer Is Needed for Follow-Up Work:**
  > *"Partial / Prospective Post-Audit Pre-Registration: Historical pre-training runs and initial corpus point estimates (Experiments 00–06, 2023–2026) were not pre-registered prior to collection. Beginning July–December 2026, all confirmatory statistical re-tests, causal manipulation gates, and cross-probe/ablation hypothesis tests (Experiments 07, 08, 13, 14, 15, and 17) locked explicit written protocols (`PROTOCOL.md` / `PREREG.md`) and analysis scripts in timestamped Git commits before evaluating outcomes or collecting new measurements, reporting all failed manipulation gates (`Exp 14`, `Exp 15`) and inconclusive contrasts (`Exp 08`, `Exp 13`) unmodified with Holm–Bonferroni or pre-declared decision rules."*
