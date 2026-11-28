# Epiplexity Paper Summary: *From Entropy to Epiplexity* (`11-28-2026`)

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/12_epiplexity_and_diversity_lit_review_start_28Nov2026/epiplexity_summary.md>
**Source:** Marc Finzi, Shikai Qiu, Yiding Jiang, Pavel Izmailov, J. Zico Kolter, and Andrew Gordon Wilson, *"From Entropy to Epiplexity: Rethinking Information for Computationally Bounded Intelligence"* (`arXiv:2601.03220v2`, v1 Jan 6, 2026; v2 Mar 16, 2026; code `https://github.com/shikaiqiu/epiplexity`; verified directly against full arXiv HTML `https://arxiv.org/html/2601.03220`).
**As of:** `11-28-2026`
**TLDR:** Epiplexity ($\mathrm{S}_T$) formalizes the structural, learnable information that a computationally bounded observer (time budget $T$) extracts from data into its weights under a time-bounded two-part Minimum Description Length (MDL) objective, separating reusable structure from unpredictable **time-bounded entropy** ($\mathrm{H}_T$). Measured practically via prequential coding (area under the online loss curve) or requential coding (cumulative student-teacher Kullback-Leibler [KL] divergence), it explains why computation creates learnable structure, why data ordering changes generalization, and why language carries more structural information than pixels, while measuring a property complementary to our Task2Vec diversity coefficient.

---

## 1. Core Motivation: Why Classical Information Theory Fails Data Selection

Classical learning theory holds the training distribution fixed and optimizes models, whereas pre-training for out-of-distribution (OOD) transfer hinges on selecting, ordering, and generating data. Two classical pillars fail here because both assume **unbounded computation**:
- **Shannon entropy** ($\mathrm{H}(X) = \mathbb{E}[\log 1/P(X)]$) attributes information solely to randomness, obeys the Data Processing Inequality (deterministic transforms cannot add information), and is symmetric under factorization ($\mathrm{H}(X,Y) = \mathrm{H}(X) + \mathrm{H}(Y\mid X) = \mathrm{H}(Y) + \mathrm{H}(X\mid Y)$).
- **Kolmogorov complexity** ($K(x)$) and related measures (sophistication, effective complexity, logical depth) do not account for the observer's limited computation, so $K(f(x)) \le K(x) + K(f) + c$ and symmetry of information hold up to $O(1)$ even when $f$ is easy to run and $f^{-1}$ is intractable.

As a result, classical theory struggles with three everyday machine learning phenomena: deterministic self-play (AlphaZero generating strategy from game rules), the effect of data ordering (arrow of time, reverse vs. forward prediction), and likelihood models acquiring richer representations than forward sampling requires.

---

## 2. Mathematical Formalization (Section 3)

1. **Time-bounded probabilistic models ($\mathcal{P}_T$, Definition 7):** Fix a prefix-free universal Turing machine $\mathcal{U}$ and a non-decreasing runtime bound $T:\mathbb{N}\to\mathbb{N}$. A program $\mathrm{P} \in \mathcal{P}_T$ over $\{0,1\}^n$ must support both:
   - exact probability evaluation $\mathrm{Prob}_{\mathrm{P}}(x) := \mathcal{U}(\mathrm{P},(0,x)) \in [0,1]$ in $\le T(n)$ steps, and
   - exact normalized sampling $\mathrm{Sample}_{\mathrm{P}}(u) := \mathcal{U}(\mathrm{P},(1,u))$ in $\le T(n)$ steps with $\Pr_u[\mathrm{Sample}_{\mathrm{P}}(u)=x] = \mathrm{Prob}_{\mathrm{P}}(x)$.
   *(Unlike $\mathcal{V}$-entropy of Xu et al. 2020, which only bounds inference-time evaluation and allows infinite search during fitting, time-bounded MDL places both model construction and evaluation under a single computational budget.)*
2. **Epiplexity and Time-Bounded Entropy (Section 3, Definition 8):** Minimize the expected time-bounded two-part MDL over $\mathcal{P}_T$:
   $$\mathrm{P}^\star \;=\; \arg\min_{\mathrm{P}\in\mathcal{P}_T}\Big\{|\mathrm{P}| + \mathbb{E}\big[-\log \mathrm{Prob}_{\mathrm{P}}(X)\big]\Big\},$$
   defining:
   - **Epiplexity:** $\mathrm{S}_T(X) := |\mathrm{P}^\star|$ (program/model bits capturing structure visible within compute $T$).
   - **Time-bounded entropy:** $\mathrm{H}_T(X) := \mathbb{E}[-\log \mathrm{Prob}_{\mathrm{P}^\star}(X)]$ (residual bits needed to code outcomes using $\mathrm{P}^\star$, capturing randomness/unpredictability for a $T$-bounded observer).
   - **Total time-bounded information:** $\mathrm{MDL}_T(X) := \mathrm{S}_T(X) + \mathrm{H}_T(X)$.
   Conditional epiplexity $\mathrm{S}_T(Y\mid X)$ and $\mathrm{S}_T(Y\mid d)$ (conditioned on a dataset or trained model string $d$) follow identically (Definition 11).

### Exact Limiting & Cryptographic Guarantees
- **Uniform noise ($U_n$ on $\{0,1\}^n$):** A constant-size program computes the uniform PMF, so even for constant time $T(n) \ge c_1$, $\mathrm{S}_T(U_n) \le c_2 = O(1)$ while $\mathrm{H}_T(U_n) \ge n$.
- **Simple periodic strings:** Alternating $0101\dots$ / $1010\dots$ yields both $\mathrm{S}_T(X) = O(1)$ and $\mathrm{H}_T(X) = O(1)$.
- **Theorem 9 (Cryptographically secure pseudorandom generators [CSPRNGs]):** For a PRG $G:\{0,1\}^k\to\{0,1\}^n$ ($n=\mathrm{poly}(k)$) with advantage $\le \varepsilon(k)$ against polynomial-time adversaries, $\mathrm{H}_{\mathrm{Poly}}(G(U_k)) \ge n - 2 - n\varepsilon(k)$ (maximal apparent randomness) while $\mathrm{S}_{\mathrm{Poly}}(G(U_k)) \le c + n\varepsilon(k)$ (near-constant learnable structure).
- **Theorem 10 (Unbounded epiplexity under one-way functions):** Assuming one-way functions secure against non-uniform probabilistic polynomial-time adversaries, there exists a sequence $\{X_n\}$ over $\{0,1\}^n$ with $\mathrm{S}_{\mathrm{Poly}}(X_n) = \Omega(\log n)$.

---

## 3. Practical Estimators for Neural Networks (Section 4)

Replacing Turing programs with $N$-parameter autoregressive neural networks trained on $D$ tokens (training compute $\approx 6ND$, evaluation compute on $\mathcal{D}=|X|$ test tokens $\approx 2N\mathcal{D}$, subject to $6ND + 2N\mathcal{D} \le T$) tuned via $\mu\mathrm{P}$:

1. **Prequential Coding (Section 4.1, Eq. 8):** Encode training tokens sequentially with online model $P_i$, giving total joint code $\sum_{i=0}^{M-1}\log 1/P_i(Z_i)$. Subtracting final data-given-model code length $\sum_{i=0}^{M-1}\log 1/P_M(Z_i)$ yields the **area under the online loss curve above final loss**:
   $$|\mathrm{P}_{\mathrm{preq}}| \;\approx\; \sum_{i=0}^{M-1}\left(\log\frac{1}{P_i(Z_i)} - \log\frac{1}{P_M(Z_i)}\right).$$
   Easy to read from standard training logs, but **heuristic**: each term is an upper bound so their difference is not a strict upper bound on $K(P_M)$, and time-bounded symmetry of information need not hold.
2. **Requential Coding (Section 4.2, Eq. 9):** Explicitly code a student $P_M^{\mathrm{s}}$ by sampling synthetic tokens $\widetilde{Z}_i \sim P_i^{\mathrm{t}}$ from synchronized teacher checkpoints $P_i^{\mathrm{t}}$ (trained on real data) using relative entropy coding:
   $$|\mathrm{P}_{\mathrm{req}}| \;=\; \sum_{i=0}^{M-1}\Big[\mathrm{KL}(P_i^{\mathrm{t}}\|P_i^{\mathrm{s}}) + \log\big(1 + \mathrm{KL}(P_i^{\mathrm{t}}\|P_i^{\mathrm{s}})\big) + 4\Big] + O(1) \;\approx\; \sum_{i=0}^{M-1}\mathrm{KL}(P_i^{\mathrm{t}}\|P_i^{\mathrm{s}}).$$
   Rigorous with an explicit decoding runtime, at higher compute cost; prequential estimates are typically larger in magnitude, yet both correlate well on dataset rankings (Figure 2c).

---

## 4. Three Apparent Information Paradoxes Resolved (Section 5)

| Paradox | Classical Theory | Epiplexity & Empirical Demonstration in `arXiv:2601.03220` |
|---|---|---|
| **1. Deterministic transforms cannot create information** | $\mathrm{H}(f(X)) \le \mathrm{H}(X)$; $I(Y;W) \le I(X;W)$ | **Theorem 12:** A PRG $G$ increases $\mathrm{H}_{\mathrm{Poly}}$ by $> n - k - n\varepsilon(k) - c$ because $G$ is easy to evaluate while $G^{-1}$ is intractable. On 100M-token 48-step Elementary Cellular Automata (ECA, grid size 64; Fig. 3), Wolfram Class II Rule 15 gives low $\mathrm{H}_T$, low $\mathrm{S}_T$; chaotic Class III Rule 30 gives high $\mathrm{H}_T$, low $\mathrm{S}_T$; complex Class IV Rule 54 gives medium $\mathrm{H}_T$ and **high $\mathrm{S}_T$**. |
| **2. Information is invariant to ordering / factorization** | $\mathrm{H}(Y\mid X)+\mathrm{H}(X)=\mathrm{H}(X\mid Y)+\mathrm{H}(Y)$ | **Theorems 13 & 25:** For a polynomial-time one-way permutation $f$, $\mathrm{H}_{\mathrm{Poly}}(X\mid Y)+\mathrm{H}_{\mathrm{Poly}}(Y) > \mathrm{H}_{\mathrm{Poly}}(Y\mid X)+\mathrm{H}_{\mathrm{Poly}}(X) + \omega(\log n)$. Confirmed empirically on 8-step ECA Rule 30 (forward modeling reaches the Shannon entropy and a RASP-L program implements it; reverse modeling keeps a persistent loss gap, Fig. 4a) and Lichess chess games (`moves -> final FEN` vs. harder inverse `final FEN -> moves`, which raises both $\mathrm{H}_T$ and $\mathrm{S}_T$, Fig. 4c). |
| **3. Likelihood modeling is merely distribution matching** | $\arg\min_P \mathbb{E}_Q[-\log P] = Q$ | **Induction & emergence (Sec. 5.3, Fig. 5):** Predicting visible outputs $Y=(m(Z), f(Z))$ with $h$ hidden latent bits forces the predictive model to induct on the hidden state and learn richer internal circuits than forward sampling uses (Markov chains & masked Rule 30). |

---

## 5. Pre-Training Modalities, Scaling Laws & OOD Generalization (Section 6)

- **Chess OOD transfer (Section 6.1, Figure 7):** Pre-training on the higher-epiplexity reverse ordering (`board -> moves`) matches forward accuracy on move-prediction puzzles and **substantially improves OOD centipawn board evaluation**, because predicting moves from a board forces the network to internalize board-state representations. *Authors' explicit caveat:* higher epiplexity measures the *amount* of extracted structure regardless of task relevance, so it does not guarantee transfer to every arbitrary downstream task.
- **Natural data modalities (Section 6.2, Figure 8a):** Using requential coding on 5B tokens (models up to 160M params at $T=6\times 10^{18}$ FLOPs), **OpenWebText carries the highest epiplexity, followed by Lichess chess, then CIFAR-5M**, where $>99\%$ of image information is random pixel-level time-bounded entropy.
- **Estimating epiplexity from Chinchilla-style scaling laws (Section 6.3, Figure 8b, Figure 9):** Under $\mathcal{L}(N,D) = E + (N/N_0)^{-\alpha} + (D/D_0)^{-\beta}$, optimal compute splitting yields $D_\infty^\star = \mathcal{D}$ and asymptotic prequential epiplexity $\mathrm{S}_\infty(X) = \frac{\beta}{1-\beta}D_0^\beta \mathcal{D}^{1-\beta}$. At $\mathcal{D}=1\mathrm{T}$ tokens and $10^{25}$ FLOPs, language $>$ VQ-tokenized images $>$ VQ-tokenized video $>$ raw pixel images (VQ video falls below same-resolution VQ images, while raw images have the least epiplexity overall).
- **Online pre-training data selection (Section 6.4, Figure 8c):** Re-analyzing **Adaptive Data Optimization (ADO; Jiang et al., 2024/2025)** on 1.3B-parameter transformers trained on 125B Pile tokens, ADO's preference for domains whose loss decreases fastest aligns with increasing the prequential epiplexity estimate (the authors' hypothesis, confirmed by ADO's higher measured epiplexity), in line with improved 7-task zero-shot accuracy and lower OOD perplexity on SlimPajama and FineWeb relative to uniform sampling.

---

## 6. Side-by-Side Comparison: Epiplexity ($\mathrm{S}_T$) vs. Task2Vec Diversity Coefficient ($\widehat{\mathrm{div}}$)

| Dimension | Epiplexity $\mathrm{S}_T(X)$ (Finzi et al., 2026) | Diversity Coefficient $\widehat{\mathrm{div}}(D)$ (Ours, Task2Vec) |
|---|---|---|
| **Mathematical object** | Model bits $\lvert\mathrm{P}^\star\rvert$ in compute-bounded two-part MDL | Expected normalized cosine distance across $N$ adapted batch Fisher diagonals |
| **Question answered** | *How many bits of learnable structure* can a $T$-bounded learner absorb? | *How much across-batch variation in task structure* exists in the corpus? |
| **Uniform random tokens (`UB`)** | **Near-constant ($O(1)$)**: tiny uniform program, maximal $\mathrm{H}_T \ge n$ | **Upper reference extreme ($\approx 0.374\text{--}0.404$)**: random token batches span orthogonal gradient directions |
| **Pseudorandom noise (CSPRNG)** | **Near-constant**: indistinguishable from uniform to $\mathrm{Poly}$-time learner | Expected large / unordered (sensitive to batch-to-batch gradient spread) |
| **Repeated constant token (`LB`)** | **Near-constant ($O(1)$)** and near-zero $\mathrm{H}_T$ | **Lower regime** ($0.055$ Pythia-160M; $0.182$ GPT-2 due to rare-token head noise) |
| **Real natural language corpora** | OpenWebText $>$ Chess $>$ CIFAR-5M | SlimPajama/FineWeb/OWT/C4/Pile ($0.239\text{--}0.252$) $>$ PubMed/USPTO ($0.161\text{--}0.173$) |
| **Measurement cost** | Requires full multi-scale training trajectories (or teacher-student distillation) | Requires no full pre-training; $N \times$ 5-epoch last-layer adaptation + Monte Carlo Fisher ($\sim 25$ min on 1 RTX A4000 for GPT-2 $N=20 \times 512$) |
| **Key limitation / failure mode** | Structure bits need not match target task; ignores heterogeneity across batches | Treats uniform noise as maximally variable; requires uniform random batching and fixed probe |

**Conclusion:** Keep Finzi et al. (2026) in main Section 4 (brief pointer + $\mathcal{V}$-information / ADO context) and Appendix B (`Related Work (cont.)` + Appendix C.4). The two metrics are complementary axes: **bits of learnable structure** ($\mathrm{S}_T$) vs. **variability of task structure** ($\widehat{\mathrm{div}}$).
