# TMLR #10746 (Forum `3ndFgcqAic`) — Follow-Up Comment & Point-by-Point Revision Mapping

---

## Single Follow-Up Summary Comment (Ready to Paste on OpenReview `3ndFgcqAic`)

Dear Action Editor and Reviewers (Scgf, 816e, and 4H4L),

Thank you again for your detailed, constructive feedback and for the opportunity to submit a full revision. We have uploaded a **revised PDF** and code release that turn all four previously untested experimental items from our November 11 discussion responses into completed results in the main text, and complete every promised writing and accounting revision:

1. **All four previously untested experiments are now completed and reported in the main paper (`Section 3`):**
   - **Valid batch-level U-statistic inference & variance decomposition (`Section 2.2`, `Algorithm 1`, `Section 3.8`):** We repaired a repeated-seed streaming bug (`sample_disjoint_batches()`) and replaced pair-level standard errors with degree-2 U-statistic leave-one-batch-out jackknife $95\%$ confidence intervals ($t_{N-1}$) and unbiased batch-level bootstraps. Holding cached batches fixed across seeds $\{42, 43, 44\}$ ($N=15\times 512$), probe/Monte Carlo seed standard deviation (`0.00037` PubMed, `0.00006` C4, `0.00052` FineWeb-Edu) is smaller than or comparable to single-seed batch-jackknife SE (`0.00060`, `0.00065`, `0.00044`).
   - **Matched-batch baselines on classic and modern pre-training corpora (`Section 3.8`, `Table 2`, `Figure 5`):** On identical $N=20\times 512$ disjoint batches across **11 real corpora** (including `SlimPajama-6B`, `FineWeb`, `FineWeb-Edu`, and `Dolma/Dolmino-Mix`), Task2Vec separates narrow technical corpora (`0.1609`–`0.1799`) from web and curated mixes (`0.2277`–`0.2524`), agrees linearly on real corpora with BGE Vendi ($r=0.935, p<0.001$) and $\mathrm{Distinct}$-$1/2$ ($r=0.913, 0.894$), and is reported side-by-side with matched-hardware wall-clock time and peak VRAM (noting transparently that $\mathrm{Distinct}$-$n$ and BGE Vendi are much cheaper for initial triage, and diagnosing GPT-2's rare-token constant-input `LB` instability).
   - **Same-text batch-grouping control (`Section 3.9`, `Figure 6`):** Holding the exact same $10{,}240$ USPTO+PubMed documents fixed ($N=20\times 512$), batch grouping shifts Task2Vec diversity from `0.1811` (uniform interleaved) to `0.2018` (length-sorted), `0.2264` (source-homogeneous), and `0.2435` (semantic-clustered), establishing uniform random batching as a mandatory comparison protocol.
   - **GINC duplicated-concept falsification & variety/disparity/balance sweeps (`Section 3.10`, `Figure 7`):** Under document-grouped GINC sampling, Task2Vec stays invariant under exact duplication of one concept across $K=1\dots 20$ (`0.0283`–`0.0291`), increases with distinct concept variety ($0.0283 \to 0.0537$ before dipping slightly at $K=20$ near the $24$-document budget), increases monotonically with concept disparity ($0.0284 \to 0.0431$), and decreases monotonically with balance skew ($0.0368 \to 0.0283$), whereas uniform i.i.d.\ short-sequence mixing averages out inter-batch variation ($\sim 0.029$).
2. **Additional validation controls added (`Sections 3.11–3.12`, `Tables 3–4`, `Figure 8`):**
   - **Cross-probe & tokenizer robustness:** Across 8 shared corpora ($N=15\times 512$), rankings correlate strongly across GPT-2 (`124M`), Pythia-160M, and Qwen2.5-0.5B (`494M`, `151,936`-token BPE): $r=0.948$ ($\rho=0.905$) GPT-2 vs.\ Qwen2.5-0.5B and $r=0.872$ ($\rho=0.833$) GPT-2 vs.\ Pythia-160M, while confirming that absolute values are probe-specific.
   - **Domain-stratified MMLU & SHA-256 checkpoint forensics:** Across four balanced $250$-question MMLU slices, the $50/50$ mixture achieves the lowest balanced macro cross-entropy in $5/5$ authentic GPT-2 triplets, and token-embedding SHA-256 checksums transparently document two corrupted/duplicated archived mixture checkpoints (`204M` and `810M`), which are excluded from authentic tallies.
3. **All requested manuscript & literature revisions completed:**
   - Tempered causal/downstream phrasing to associational cross-entropy reporting throughout, noting null accuracy/continuous MMLU benchmark correlations at these small token budgets (`Section 3.1`, `Section 5`, `Appendix H.3`).
   - Renamed synthetic extremes from strict "bounds" to **conceptual reference points / baselines** (`Table 1`, `Section 2.4`, `Section 3.8`, `Appendix C.4`, `Appendix M`).
   - Added a complete **Run & Checkpoint Census Table (`Table 7`, Appendix H)** reconciling all `45` evaluated pre-training rows (`15` triplets), `27` released checkpoints, `2` excluded duplicate artifacts, and `25` retained authentic checkpoints (`Tables 8–10`).
   - Standardized head-adaptation protocol at **$5$ epochs** throughout (`Section 2.1`, `Algorithm 1`, `Appendix J`), moved the matched baselines directly into the main text (`Section 3.8`, `Table 2`, `Figure 5`), and reconciled GPT-4o human-proxy agreement on all $30$ annotated pairs (`26/30 = 86.7%`, $\kappa = 0.73$, `Section 3.6`).
   - Expanded related work (`Section 4`, `Appendix B`) to situate the diversity coefficient alongside compute-bounded epiplexity (`Finzi et al., 2026`), EmbDivBench (`Su et al., 2026`), formal diversity decomposition (`Stirling, 2007`), and recent data-mixing/curation methods.
   - Kept our controlled pre-training scope explicitly bounded to `51M`–`7B` parameters and up to `2.2B` tokens rather than launching a `10B`–`50B`-token study, stating this scope limit clearly in `Section 5`.

We are happy to clarify any remaining details.

---

## Point-by-Point Reviewer Mapping

We thank Action Editor **Giannis Daras** and Reviewers **Scgf**, **816e**, and **4H4L** for thorough, constructive reviews and for granting time to execute the full revision suite promised in our `11-11-2026` rebuttals. Below we map every commitment made during discussion to the exact sections, tables, figures, and code fixes in the revised manuscript.

---

### Reviewer `Scgf` (Rebuttal Parts 1 & 2)

1. **Statistical Uncertainty, U-Statistic CIs & Seed-vs-Batch Variance:**
   - **Code & Method (`src/diversity/task_similarity.py`, `src/diversity/task2vec.py`, Section 2.1, Algorithm 1, Section 2.2 & Section 3.8):** Added leave-one-batch-out jackknife $95\%$ CIs ($t_{N-1}$ over disjoint batches), unbiased batch-level bootstrap (resampling $N$ batch indices strictly over off-diagonal pairs $i \neq j$), and two-sample U-statistic difference tests. For strict backward compatibility with Table 1, the GPT-2, Pythia-160M, and Qwen2.5-0.5B tables in the revised manuscript (Tables 2–3) retain the legacy `get_lm_loss(logits, target)` target indexing in Monte Carlo Fisher computation, while our released repository fixes the 1-token offset and padding-masking bug by default (`legacy_shift_mc_targets=False`, Section 2.1).
   - **Variance Decomposition (Section 3.8):** Holding cached batches fixed while varying adaptation and Monte Carlo Fisher seeds across $\{42, 43, 44\}$ ($N=15 \times 512$) on PubMed ($0.1731, 0.1735, 0.1728$), C4 ($0.2390, 0.2389, 0.2389$), and FineWeb-Edu ($0.2329, 0.2326, 0.2336$), probe/MC seed standard deviation ($0.00037$, $0.00006$, $0.00052$) is smaller than or comparable to single-seed batch-jackknife SE ($0.00060$, $0.00065$, $0.00044$ at seed 42; seed 44 jackknife SE `0.00103`).
2. **Matched-Batch Baselines + Modern Pre-Training Corpora + Compute Cost:**
   - **Bug Fix (`src/diversity/div_coeff.py`, Section 2.2):** Removed a constant-seed `.shuffle(seed)` bug inside the batch loop that previously repeated streaming batches, replacing it with single-shuffle `sample_disjoint_batches()`.
   - **Evaluation (Table 2, Figure 5, Section 3.8):** Evaluated $N=20 \times 512$ identical disjoint batches across **11 real corpora**: USPTO ($0.1609$), PubMed Abstracts ($0.1729$), USPTO+PubMed ($0.1799$), WikiText-103 ($0.2277$), FineWeb-Edu ($0.2327$), C4 ($0.2392$), The Pile ($0.2406$), Dolma/Dolmino-Mix ($0.2410$), OpenWebText ($0.2411$), FineWeb ($0.2449$), and SlimPajama-6B ($0.2524$), alongside `LB` and `UB` ($N=15$), comparing Task2Vec against pooled $200$-document ($10$/batch; $150$ for `LB`/`UB`) SBERT/BGE/mean-pooled-GPT-2 Vendi & RKE, within-batch `Distinct-1..4` ($10{,}240$ docs), and 20-topic LDA ($2{,}000$ docs).
   - **Concatenation Test:** Interleaved USPTO+PubMed strictly exceeds both USPTO ($+0.0190, \mathrm{SE}=0.0007, p < 10^{-3}$) and PubMed ($+0.0071, \mathrm{SE}=0.0007, p < 10^{-3}$).
   - **Cross-Metric Correlations ($n=11$):** Once matched on identical disjoint batches, Task2Vec agrees linearly with BGE Vendi ($r=0.935, p<0.001$; $\rho=0.518, \tau=0.345$), $\mathrm{Distinct}$-$1$ ($r=0.913$; $\rho=0.618, \tau=0.491$), $\mathrm{Distinct}$-$2$ ($r=0.894$; $\rho=0.736, \tau=0.600$), and SBERT Vendi ($r=0.820$; $\rho=0.636, \tau=0.564$), while mean-pooled GPT-2 embedding Vendi ($r=0.486$) and 20-topic LDA ($r=0.083$) correlate weakly.
   - **Wall-Clock Time & VRAM:** Documented transparently on RTX A4000 ($N=20 \times 512$): Task2Vec median $1{,}511$\,s (`10,240` docs, $3.84$\,GB VRAM) vs.\ $\mathrm{Distinct}$-$n$ $1.32$\,s (`10,240` docs), SBERT $4.48$\,s (`2,560` encoded docs), GPT-2 hidden states $5.34$\,s (`1,280` encoded docs), LDA $13.30$\,s (`2,000` docs), and BGE $38.37$\,s (`2,560` encoded docs).
   - **Honest `LB` Diagnostic:** Explained why GPT-2's constant-token `LB` ($0.1820$ $[0.1402, 0.2238]$) reflects pre-adaptation noise on rare tokens (`rand_tok 41905`: $0.1877$ at `epochs=5` vs.\ $0.2126$ at `epochs=0` vs.\ $0.1049$ for frequent `" the"`), whereas Pythia-160M yields $0.0552$ $[0.0356, 0.0749]$.
3. **Probe & Tokenizer Sensitivity:**
   - **Section 3.11, Table 3, Figure 8:** Tested `gpt2` ($124$\,M), `EleutherAI/pythia-160m`, and `Qwen/Qwen2.5-0.5B` ($494$\,M, $151{,}936$-vocab BPE, `bfloat16`) across 8 shared real corpora ($N=15 \times 512$). Rankings align strongly across all pairs: GPT-2 vs.\ Qwen2.5-0.5B ($r=0.948, \rho=0.905, \tau=0.786$), GPT-2 vs.\ Pythia-160M ($r=0.872, \rho=0.833, \tau=0.714$), Pythia-160M vs.\ Qwen2.5-0.5B ($r=0.862, \rho=0.786, \tau=0.643$), noting that absolute magnitudes remain probe-specific.
4. **Writing, Arithmetic Audits, Census Table & GPT-4o Reconciliation:**
   - Added dedicated **Run & Checkpoint Census Table (`Table 7`, Appendix H)** reconciling all 45 evaluated CE rows (`Tables 8–9`), 27 released checkpoints, 2 excluded duplicate artifacts, and 25 retained authentic checkpoints (`Table 10`).
   - Audited all 90 `Tables 8–9` (formerly Tables 4–5) `CE (PPL)` pairs (`exp(7.83)=2514.9`, `exp(7.54)=1881.8`), fixed caption swaps and head-adaptation epoch metadata (`5` epochs everywhere), renamed `LB`/`UB` bounds to conceptual reference points, reconciled GPT-4o agreement across all 30 pairs (**$26/30 = 86.7\%$**, $95\%$ Wilson CI $[70.3\%, 94.7\%]$, $\kappa = 0.73$, `Section 3.6`), and tempered all causal/downstream wording to strictly associational cross-entropy reporting.

---

### Reviewer `816e`

1. **Batch-Construction Mechanism & Fixed-Corpus Control:**
   - **Section 3.9, Figure 6:** Holding the exact same $10{,}240$ USPTO+PubMed documents fixed ($N=20 \times 512$), tested four grouping schemes: `uniform_interleaved` ($0.1811$ $[0.1794, 0.1828]$), `length_sorted` ($0.2018$, $+0.0207$, two-sample jackknife Wald $p=0.0015$, treating reshuffled batches as independent), `source_homogeneous` ($0.2264$, $+0.0453, p<10^{-3}$), and `semantic_clustered` ($0.2435$, $+0.0624, p<10^{-3}$). Establishes standardized random batch shuffling as a mandatory protocol rule and explains Law-of-Large-Numbers within-batch averaging.
2. **Domain-Stratified MMLU Validation & Checkpoint Integrity Audit:**
   - **Section 3.12, Table 4, Table 7:** Evaluated 20 GPT-2 checkpoints across four balanced $250$-question MMLU slices (`Medical`, `Law & Business`, `STEM`, `Humanities`). Mixture achieves the lowest balanced macro-CE (and lowest Medical CE) in **$5/5$ verified distinct triplets**.
   - **Forensic Transparency:** Audited token-embedding SHA-256 checksums across all checkpoints, uncovering and explicitly documenting two corrupted/duplicated archived mixture checkpoints (`204M-1.31B Mix` identical to `204M-1.31B USPTO`; `810M-2B Mix` identical in parameter count and `wte` hash to `117M-2.2B USPTO`).
3. **Epiplexity, Scope & Related Work Positioning:**
   - **Section 4 (`04_related_work.tex`), Section 5, Appendix B, `dmlr_bib_refs.bib`:** Expanded literature positioning across data selection/mixing (`QuRating`, `RegMix`, `Data Mixing Laws`, `QuaDMix`, `Nemotron-CLIMB`, `Spokes`, `SoftDedup`, `DataDecide`, `Repetition Mismatch`, `Sam et al. 2025`, `Behnia et al. 2025`), diversity metrics (`Stirling 2007`, `Leinster & Cobbold 2012`, `Vendi`, `RKE`, `Yu et al. 2022`, `DCScore`, `NovelSum`, `Su et al. 2026`, `Guo et al. 2025`, `Shaib et al. 2025`, `Esteve et al. 2025`), compute-bounded structural information ($\mathcal{V}$-information and `Finzi et al. 2026` epiplexity with prequential/requential coding and `ADO`), and scaling/model-collapse literature (`FineWeb2`, `WRAP`, `BeyondWeb`, `Gerstgrasser et al. 2024`). Stated pretrained GPT-2 head initialization cleanly (`Section 2.1`) and scoped pre-training claims to `51M`–`7B` models up to `2.2B` tokens without claiming `10B`–`50B` frontier scaling (`Section 5`).

---

### Reviewer `4H4L`

1. **Formal Diversity Decomposition (Variety, Balance, Disparity) & Exact-Duplication Falsification:**
   - **Section 3.10, Figure 7:** Constructed controlled $50$-symbol HMM grammar mixtures under both document-grouped sampling (matching Section 3.5) and i.i.d.\ short-sequence sampling ($N=15 \times 128$):
     - *Exact duplication control ($K=1\dots 20$ copies of HMM 0):* Task2Vec stays invariant (`0.0291, 0.0288, 0.0283, 0.0285, 0.0285`).
     - *Variety ($K=1\dots 20$ distinct HMMs, doc-grouped):* rises $0.0283 \to 0.0537$ at $K=10$ before dipping to $0.0437$ $[0.0336, 0.0539]$ at $K=20$ near the $24$-document budget ($r=0.481, \rho=0.70, \tau=0.60$; $n=5, p_\rho=0.188, p_\tau=0.233$), while i.i.d.\ short-sequence mixing stays flat ($\sim 0.029$), demonstrating batch-level sensitivity.
     - *Disparity ($\varepsilon=0.0\dots 1.0$, $K=5$, doc-grouped):* rises $0.0284 \to 0.0314 \to 0.0314 \to 0.0431$ ($r=0.948, \rho=1.0, \tau=1.0$; $n=4, p_r=0.052, p_\tau=0.083$).
     - *Balance skew ($p=0.50\dots 0.99$, $K=2$, doc-grouped):* drops $0.0368 \to 0.0336 \to 0.0283$ ($r=-0.928, \rho=-1.0, \tau=-1.0$; $n=3, p_r=0.243, p_\tau=0.333$).
2. **Broader Baseline Comparison & Cross-Probe Invariance:**
   - Covered in `Section 3.8` (`Table 2`, `Figure 5`) and `Section 3.11` (`Table 3`, `Figure 8`) across GPT-2, Pythia-160M, Qwen2.5-0.5B, SBERT/BGE Vendi & RKE, $\mathrm{Distinct}$-$n$, and LDA.
