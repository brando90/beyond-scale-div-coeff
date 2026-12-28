# Experiment 16: Exact Token-Embedding (`wte`) Support Anatomy of Task2Vec & Root-Cause Diagnosis of the Exp 14–15 Manipulation Inversion

- **Date:** `12-28-2026` (As of `12-28-2026`)
- **Status:** `COMPLETED` (pure-CPU exact algebraic + empirical audit of `51` saved GPT-2 Task2Vec Hessian analyses across `48` unique `.npy` files spanning Experiments 11, 14, and 15; `$0.00` paid API spend; zero GPU contention)
- **Paper:** *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* (TMLR submission `#10746`, OpenReview `3ndFgcqAic`)
- **Experiment Folder:** `experiments/16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026/`
- **Companion Google Doc (Rule 92):** <https://docs.google.com/document/d/1xkrHND0Jw6Dhm1UG9X6zZlqwuYYkiQKDUgd9i9EI898/edit>
- **Verdict:** **DIAGNOSED TO MACHINE PRECISION (`max_identity_err = 9.16e-16`)** — Both the Exp 15 `6/6` manipulation reversal (`-0.0081` to `-0.0090`, all confirmation CIs `< 0`) and the broader behavior of GPT-2 Task2Vec across all `11` real corpora (`Exp 11 A2`) and `5` `Exp 14 A1` arms are governed by a two-part mechanism: (1) **the sparse input token-embedding matrix `transformer.wte` (`50,257` rows) accounts for `94.9%–96.7%` of full GPT-2 Task2Vec** (`70.6%–76.0%` strictly batch-disjoint `wte` XOR tokens, `18.3%–23.7%` shared active `wte` tokens, and `1.5%–1.8%` below-threshold `wte` rows), whereas all 12 Transformer blocks contribute only `3.3%–5.1%`, and a closed-form support-XOR approximation $f_{\mathrm{XOR}}$ achieves exact `11/11` rank identity ($\rho = +1.0000$, $r = +0.9947$, $p = 3.46 \times 10^{-10}$, though underestimating absolute scores by MAE `0.0335`); and (2) **full-pool diagnostics show SVD-100 TF-IDF centroid distance negatively correlates with document type-token ratio once length is controlled** (`partial_r(disp, TTR | log_len) = -0.2406` on USPTO $N=89{,}468$, `-0.1783` on PubMed $N=204{,}232$; median-distance split gives higher near-centroid TTR in `285/320` USPTO and `292/320` PubMed strata), matching why Exp 15's `6`-fold cumulative-token-mass split put `+1,178..+1,411` (USPTO) and `+2,612..+2,777` (PubMed) more unique tokens and `+526.5..+591.6` (mean `+556.8`) more batch-pair input-token XOR into nominal `LOW`. Across the `6` confirmation folds, total `wte` drives **`98.2%–111.4%`** (mean `106.2%`) of the negative gap (`81.0%–91.2%`, mean `85.9%`, from disjoint `wte` XOR alone, plus `~20.3%` from shared active `wte`), while the 12 Transformer blocks move positively (`HIGH > LOW`) in `5/6` confirmation folds (additive `blocks` contribution `+0.000532`, $t_5 = +2.81$, $p = 0.038$; renormalized `BLOCKS_ONLY` score `+0.000528`, $t_5 = +2.28$, $p = 0.072$).

---

## 1. Exact Algebraic Identity & Closed-Form `wte` Support Approximation

For any two batches $B_i, B_j$ with non-negative filterwise diagonal Fisher vectors $h_i, h_j \in \mathbb{R}_{\ge 0}^{P}$ ($P = 134{,}993$ for GPT-2: `50,257` `transformer.wte` token rows, `1,024` `transformer.wpe` positional rows, and `83,712` Transformer-block filters across layers `0..11` plus `ln_f`), Achille et al.'s symmetric pair normalization sets
$$u_k = \frac{h_{i,k}}{h_{i,k} + h_{j,k} + \epsilon}, \qquad v_k = \frac{h_{j,k}}{h_{i,k} + h_{j,k} + \epsilon}, \qquad \epsilon = 10^{-8}.$$
Writing $\hat{u} = u / \|u\|_2$ and $\hat{v} = v / \|v\|_2$, cosine distance decomposes **exactly and additively** over any partition of coordinates $G \in \{\mathrm{wte}, \mathrm{wpe}, \mathrm{blocks}\}$:
$$d_{\cos}(u, v) = 1 - \langle \hat{u}, \hat{v} \rangle = \frac{1}{2} \sum_{k=1}^{P} (\hat{u}_k - \hat{v}_k)^2 = C_{\mathrm{wte}} + C_{\mathrm{wpe}} + C_{\mathrm{blocks}}.$$
Across all `51` Hessian analyses (`48` unique `.npy` files spanning Experiments 11, 14, and 15), this identity holds to `max_identity_err = 9.16e-16` (IEEE-754 float64 machine precision; summing the saved additive shares matches `full_mean` to `8.33e-17`).

Why does `transformer.wte` dominate by $\sim 20\times$?
- Nearly all `83,712` Transformer-block coordinates (empirically $P_{\mathrm{blk,act}} = 81{,}830$ typical active filters; actual pair-active range `80,523–81,999` across the `11` real corpora) are dense across both batches with low batch-to-batch coefficient of variation ($\mathrm{CV} \approx 0.083$), so $u_k \approx v_k \approx \frac{1}{2}$: they supply $\approx \frac{1}{4} P_{\mathrm{blk,act}} \approx 20{,}458$ to $\|u\|_2^2$ while contributing tiny squared differences (`3.3%–5.1%` of total $d_{\cos}$).
- By contrast, `transformer.wte` is a **sparse token lookup table** (also weight-tied to `lm_head.weight`): across all `12` Exp 15 confirmation arms, **`89.76%–89.92%`** (mean `89.84%`) of *all* active `wte` Fisher rows ($h_{b,t} > 10^{-8}$) are literally the input token IDs present in batch $b$ (the remaining `~10.2%` active rows absent from batch inputs are consistent with weight-tied `lm_head` Monte Carlo output sampling, though individual sampled targets were not logged).
- Every token active in exactly one of the two batches ($t \in S_i \triangle S_j$, the batch-pair symmetric difference / XOR) has $(u_t, v_t) \approx (1, 0)$ or $(0, 1)$, contributing $(u_t - v_t)^2 \approx 1.0$. Assuming balanced batch norms ($|S_i \setminus S_j| \approx |S_j \setminus S_i|$) and neglecting shared-row variance, threshold residuals, and block/`wpe` contributions gives the closed-form support approximation:
$$f_{\mathrm{XOR}}(S_i, S_j) = \frac{\frac{1}{2}|S_i \triangle S_j|}{\frac{1}{2}|S_i \triangle S_j| + \frac{1}{4}|S_i \cap S_j| + \frac{1}{4}P_{\mathrm{blk,act}}}, \qquad P_{\mathrm{blk,act}} = 81{,}830.$$
Because $f_{\mathrm{XOR}}$ omits shared active `wte` variation (`18.3%–23.7%`), below-threshold `wte` (`1.5%–1.8%`), and `blocks`/`wpe` (`3.3%–5.1%`), it systematically underestimates absolute scores across the `11` real corpora (`MAE = 0.0335`, `MRE = 15.4%`) while preserving exact rank order ($\rho = +1.0000$, $r = +0.9947$). Using total architecture block filters $P_{\mathrm{blk}} = 83{,}712$ instead of $81{,}830$ yields virtually identical correlation ($r = +0.99464, \rho = +1.0000$).

---

## 2. Exp 11 A2: Layer Anatomy Across All 11 Real Corpora + `LB`/`UB`

From `outputs/exp11_a2_decomposition.csv` ($N = 20 \times 512$ disjoint batches, `seed=42`; $N = 15$ for `lb`/`ub`):

| Corpus | Full Task2Vec | All `wte` (`%`) | `wte` XOR (`%`) | `wte` Shared (`%`) | Blocks (`%`) | Closed-Form $f_{\mathrm{XOR}}$ | `BLOCKS_ONLY` $\pm$ Jack SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uspto` | `0.16089` | `0.15264` (`94.9%`) | `71.9%` | `21.4%` | `0.00820` (`5.1%`) | `0.13114` | `0.01014 ± 0.00053` |
| `pubmed` | `0.17287` | `0.16580` (`95.9%`) | `70.6%` | `23.7%` | `0.00705` (`4.1%`) | `0.14148` | `0.00894 ± 0.00018` |
| `uspto_pubmed_mix` | `0.17994` | `0.17246` (`95.8%`) | `71.5%` | `22.8%` | `0.00744` (`4.1%`) | `0.14731` | `0.00951 ± 0.00018` |
| `wikitext103` | `0.22767` | `0.21857` (`96.0%`) | `74.6%` | `19.7%` | `0.00899` (`3.9%`) | `0.18502` | `0.01221 ± 0.00025` |
| `fineweb_edu` | `0.23267` | `0.22493` (`96.7%`) | `75.4%` | `19.5%` | `0.00769` (`3.3%`) | `0.20139` | `0.01054 ± 0.00018` |
| `c4` | `0.23916` | `0.23000` (`96.2%`) | `76.0%` | `18.3%` | `0.00911` (`3.8%`) | `0.20522` | `0.01256 ± 0.00041` |
| `the_pile` | `0.24064` | `0.23059` (`95.8%`) | `75.2%` | `18.9%` | `0.00999` (`4.2%`) | `0.20663` | `0.01370 ± 0.00049` |
| `dolma` | `0.24097` | `0.23265` (`96.5%`) | `75.4%` | `19.3%` | `0.00828` (`3.4%`) | `0.20767` | `0.01144 ± 0.00051` |
| `openwebtext` | `0.24109` | `0.23131` (`95.9%`) | `75.5%` | `18.6%` | `0.00971` (`4.0%`) | `0.21038` | `0.01337 ± 0.00100` |
| `fineweb` | `0.24488` | `0.23584` (`96.3%`) | `75.6%` | `18.9%` | `0.00897` (`3.7%`) | `0.21212` | `0.01249 ± 0.00135` |
| `slimpajama` | `0.25242` | `0.24234` (`96.0%`) | `75.4%` | `18.8%` | `0.01003` (`4.0%`) | `0.21608` | `0.01404 ± 0.00075` |
| `lb` (1-tok ref) | `0.18200` | `0.04508` (`24.8%`) | `23.7%` | `0.9%` | `0.13590` (`74.7%`) | `0.01153` | `0.14293 ± 0.02030` |
| `ub` (uniform ref) | `0.37392` | `0.37007` (`99.0%`) | `64.8%` | `33.2%` | `0.00384` (`1.0%`) | `0.27032` | `0.00747 ± 0.00009` |

*(Note: Remaining `1.5%–1.8%` of `all wte` on real corpora comes from below-threshold `wte` rows `<= 1e-8`, and `wpe` contributes `0.018%–0.0505%`.)*

Key findings across the `11` real corpora:
1. **`wte` dominance:** All `transformer.wte` rows supply **`94.87%–96.67%`** of full GPT-2 Task2Vec (`70.60%–76.05%` strictly disjoint `wte` XOR, `18.34%–23.73%` shared active `wte`, `1.52%–1.84%` below-threshold); the 12 Transformer blocks supply only **`3.30%–5.10%`**.
2. **Exact rank identity with closed-form `wte` XOR:** Across the `11` real corpora, `r(full, closed_form_xor) = +0.9947` ($p = 3.46 \times 10^{-10}$, **Spearman $\rho = +1.0000$**, `11/11` exact rank order; raw `wte_xor_mean` gives $r = +0.9932$, $\rho = +1.0000$).
3. **Unified explanation of `UB`, `LB`, and cross-probe scale:**
   - `UB` (uniform random vocabulary noise) spikes to `0.3739` because `98.97%` comes from `wte` (`64.78%` disjoint XOR + `33.16%` shared active rows + `1.03%` below-threshold); when `wte`/`wpe` are excluded (`BLOCKS_ONLY`), **`UB` drops to `0.00747 ± 0.00009` — strictly BELOW all 11 real corpora (`0.00894–0.01404`)**, while real-corpus rankings remain strongly correlated ($r = +0.8419, p = 0.00115; \rho = +0.8091$).
   - **Honest trade-off of `BLOCKS_ONLY`:** Under uniform `50/50` interleaving, `uspto_pubmed_mix` (`0.00951 ± 0.00018`) sits *between* `pubmed` (`0.00894 ± 0.00018`) and `uspto` (`0.01014 ± 0.00053`) on `BLOCKS_ONLY`. For `Mix - USPTO` (`+0.01905` on full Task2Vec), total `wte` explains `104.0%` of the gain (`68.5%` from disjoint `wte` XOR + `34.5%` from shared active `wte` + `1.0%` below-threshold), whereas additive `blocks` decline slightly (`-0.00076`).
   - `LB` (single repeated rare token) is `74.67%` `blocks` noise (`0.1429 ± 0.0203`) because with only `298` active `wte` coordinates and near-zero Fisher curvature, Monte Carlo sampling noise dominates `blocks`.
   - `Qwen2.5-0.5B` has $P_{\mathrm{blk}} = 348{,}032$ dense block filters ($4.16\times$ GPT-2's `83,712`), providing a plausible structural denominator explanation consistent with its narrower absolute scale (`2.36×` mean GPT-2/Qwen ratio across `8` corpora in Table 3; Qwen's per-layer Hessians were not saved or decomposed directly).
4. **Multi-seed stability (`N=15`, seeds `{42, 43, 44}`):** `BLOCKS_ONLY` remains seed-stable relative to batch jackknife SE on `pubmed` (`seed_sd=0.00011` vs `mean_jack_se=0.00019`), `c4` (`0.00038` vs `0.00046`), and `fineweb_edu` (`0.00072` vs `0.00062`).

---

## 3. Root-Cause Diagnosis of Exp 15 (`6/6` Reversal) & Exp 14 A1

### Stage 1: Full-pool SVD-100 centroid distance anti-correlates with within-length lexical richness
Full-pool diagnostics on the entire USPTO (`N = 89,468` docs) and PubMed (`N = 204,232` docs) training pools under the `prep_pairs.py` TF-IDF-SVD-100 clustering pipeline (`TfidfTransformer(sublinear_tf=True) -> TruncatedSVD(100) -> L2-normalize -> MiniBatchKMeans(16)`):
- Unconditionally on USPTO, `r(disp, TTR) = +0.1834` is positive *only* because shorter documents simultaneously have higher TTR (`r(TTR, log_len) = -0.8815`) and higher centroid distance (`r(disp, log_len) = -0.3298`).
- Controlling continuous `log(length)`, the partial correlation reverses strictly **negative** in both domains:
  - **USPTO (`N = 89,468`):** `partial_r(disp, TTR | log_len) = -0.2406` ($t = -74.13$, $p < 10^{-300}$); a full-pool median-distance split within the `320` (`16 × 20`) cluster-by-length strata gives higher near-centroid mean TTR in **`285 / 320` strata (`89.1%`)**.
  - **PubMed (`N = 204,232`):** `partial_r(disp, TTR | log_len) = -0.1783` ($t = -81.89$, $p < 10^{-300}$); median-distance split gives higher near-centroid mean TTR in **`292 / 320` strata (`91.3%`)**.
- Geometrically, low-TTR documents concentrate sublinear TF-IDF weight onto a few repeated specialized tokens, inflating pre-normalization SVD norm (`r(||Z_raw||, TTR) = -0.5248` USPTO / `-0.4289` PubMed) and angular dispersion (`r(disp, ||Z_raw||) = +0.2484` / `+0.4673`), whereas high-TTR documents average across many term directions and sit closer to the cluster centroid (`LOW`).
- Note that these full-pool diagnostics use continuous `log(length)` and median-distance splits, whereas `prep_pairs.py` partitions into `6` folds and splits each fold×stratum by cumulative token mass; directly inspecting the resulting `6` Exp 15 pairs confirms the exact same direction in **`6/6` pairs**: `LOW` contained `+1,178..+1,411` more unique tokens in USPTO (`4.8M` pool), `+2,612..+2,777` more unique tokens in PubMed (`4.8M` pool), higher confirmation `Distinct-1` (`0.1494` vs `0.1427`, `6/6`), higher confirmation `Distinct-2` (`0.6291` vs `0.6131`, `6/6`), and **`+526.5..+591.6` (mean `+556.8`) more batch-pair input-token XOR (`6/6` confirm; mean `+591.8` screen)**.

### Stage 2: Exact Exp 15 confirmation gap decomposition (`outputs/exp15_decomposition.csv`, `seed=1042`, `gap = HIGH - LOW`)

| Pair | Full Gap | All `wte` Gap (`%` of Full) | `wte` XOR Gap (`%` of Full) | Additive Blocks Gap | `BLOCKS_ONLY` Gap $\pm$ $1.96\,\mathrm{SE}$ | Input-Token XOR Gap |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | `-0.00812` | `-0.00839` (`103.3%`) | `-0.00657` (`81.0%`) | `+0.00027` | `+0.00022 ± 0.00109` | `-526.5` |
| 1 | `-0.00825` | `-0.00907` (`109.9%`) | `-0.00724` (`87.7%`) | `+0.00081` | `+0.00087 ± 0.00164` | `-543.1` |
| 2 | `-0.00878` | `-0.00975` (`111.0%`) | `-0.00771` (`87.7%`) | `+0.00097` | `+0.00106 ± 0.00113` | `-591.6` |
| 3 | `-0.00853` | `-0.00838` (`98.2%`) | `-0.00695` (`81.5%`) | `-0.00015` | `-0.00032 ± 0.00070` | `-531.8` |
| 4 | `-0.00881` | `-0.00981` (`111.4%`) | `-0.00804` (`91.2%`) | `+0.00100` | `+0.00109 ± 0.00290` | `-583.9` |
| 5 | `-0.00895` | `-0.00925` (`103.3%`) | `-0.00767` (`85.7%`) | `+0.00030` | `+0.00024 ± 0.00110` | `-563.9` |
| **Mean** | **`-0.00858`** | **`-0.00911` (`106.2%`)** | **`-0.00736` (`85.9%`)** | **`+0.000532` ($t_5=+2.81, p=0.038$)** | **`+0.000528` ($t_5=+2.28, p=0.072$)** | **`-556.8`** |

- Across the `6` confirmation folds, total `wte` explains **`98.2%–111.4%`** (mean `106.2%`) of the negative full gap — decomposing into **`81.0%–91.2%`** (mean `85.9%`) from disjoint `wte` XOR and `~20.3%` from shared active `wte` rows. Both block measures move positively in `5/6` folds (`additive blocks`: `+0.000532`, $t_5=+2.81, p=0.038$, exact two-sided sign-flip $p=0.0625$; `BLOCKS_ONLY`: `+0.000528`, $t_5=+2.28, p=0.072$, sign-flip $p=0.125$). On screening (`seed=42`), total `wte` accounts for `96.6%–113.3%` (mean `104.0%`) of the negative full gap (`-0.00936`), while `3/6` folds are positive on blocks (additive $p=0.273$, `BLOCKS_ONLY` `+0.00031, p=0.430`).
- Descriptively, across the `12` pooled arms of each phase, pure zero-GPU input-token XOR correlates at **`r = +0.9959`** (confirm) and **`r = +0.9963`** (screen); because the `12` arms are `6` paired folds, this pooled correlation is driven by between-arm separation (within-arm confirm `r = 0.615` LOW, `0.113` HIGH; across the `6` paired differences `r = 0.783, p = 0.065`).
- **Exp 14 A1 (`5` arms: `low0, high0, low1, high1, sweep_p050`):** Pure input-token XOR correlates with full GPT-2 Task2Vec at **`r = +0.9977` ($p = 0.00013$)** (`low0 = 8,042.5 -> 0.1917`, `sweep_p050 = 7,177.9 -> 0.1729`, `high1 = 7,160.4 -> 0.1734`, `high0 = 7,147.6 -> 0.1724`, `low1 = 6,648.7 -> 0.1638`). Exp 14's `LOW0` inversion occurred because its randomly drawn k-means clusters carried `+894.9` more lexical XOR tokens than `HIGH0` (`+882.1` vs `HIGH1`) alongside higher `BLOCKS_ONLY` (`0.01616` vs `0.01021–0.01191`).

---

## 4. Scientific & Methodological Implications

1. **Confound risk for within-topic causal interventions under full GPT-2 Task2Vec:** Because `wte` accounts for `94.9%–96.7%` of full GPT-2 Task2Vec (`70.6%–76.0%` disjoint XOR + `18.3%–23.7%` shared-token variation), any naive within-topic, fixed-length subset contrast that creates a large full-Task2Vec gap risks being driven predominantly by `wte` lexical-support or token-frequency shifts rather than deeper network curvature (note: shared-row weight shifts alone can move full Task2Vec without changing XOR, so matching both lexical XOR and token-frequency distributions—or isolating `BLOCKS_ONLY`—is needed to test non-lexical Fisher diversity cleanly).
2. **Actionable integration into TMLR `#10746`:** Disclosed transparently across `Section 3.13`, `Figure 9`, `Section 5`, `Appendix C.2`, `Appendix M`, and `openreview_revision_response.md` alongside Exps 13–15, reporting `BLOCKS_ONLY` (`83,712` non-embedding filters) as a complementary diagnostic that drops `UB` below every real corpus (`0.00747 < 0.00894–0.01404`) while clarifying that uniform-mixture gains in full Task2Vec come from `wte` rather than block-curvature expansion.

---

## 5. Artifacts & Reproducibility

- `extract_exp16_from_snap.py`: parameterized pure-CPU extraction script (`--mode hess|lex` with explicit directory flags, zero hardcoded user paths).
- `outputs/exp16_hess.json` (`51` Hessian analyses / `48` unique SHA-256 `.npy` files), `outputs/exp16_lex.json`, `outputs/exp16_summary.json`, `outputs/exp11_a2_decomposition.csv`, `outputs/exp14_a1_decomposition.csv`, `outputs/exp15_decomposition.csv` (explicitly un-ignored in `.gitignore` and packaged in the rebuilt anonymous supplementary archive).
- `analyze_and_plot_exp16.py`: offline replay & figure generator -> `plots/exp16_wte_dominance_and_exp15_inversion.{png,pdf}`.
- `tests/test_exp16_wte_anatomy.py`: deterministic unit tests verifying machine-precision algebraic identity (`< 1e-12`), exact agreement across all `48` unique committed Exp 11 / 14 / 15 JSONs (falling back to the anonymous archive when `outputs/` is absent), and all scientific assertions.
- `qa/QA_agy_carbon_high_12-28-2026.md` & `qa/QA_codex_personal_12-28-2026.md`: independent dual-family adversarial QA audits whose verified findings were resolved prior to final commit.
