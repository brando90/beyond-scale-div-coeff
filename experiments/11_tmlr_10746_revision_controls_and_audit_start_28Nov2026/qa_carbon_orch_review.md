# Light QA Audit — TMLR #10746 / DMLR Revision

## Blockers

### B1. FineWeb-Edu 3-seed variance contradicts reported numbers and headline claim
- **Files & Lines:**
  - [a2_summary.json](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/analysis/a2_summary.json#L167-L175) (`fineweb_edu`: `seed_means_N15 = [0.232878, 0.232616, 0.233622]`, `seed_std = 0.000522`, `batch_jackknife_se_N15 = 0.000436`)
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L211) (claims `0.00019` across `{42,43}` vs `0.00044` under "Across seeds $\{42, 43, 44\}$", asserting "between-seed standard deviation is tiny compared to the single-seed batch-jackknife standard error")
  - [results.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/results.md#L57) (reports 2-seed `{42, 43}` `seed_std = 0.00019` while noting `seed=44` exists in `outputs/a2/`)
  - [openreview_revision_response.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md#L11) (omits the `{42, 43}` caveat entirely, stating `{42, 43, 44}` gave `0.00019` on FineWeb-Edu and claiming between-seed SD is `1.6x--10x` smaller than batch-jackknife SE)
- **Issue:** Including the completed `seed=44` run ([fineweb_edu_seed44.json](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/outputs/a2/fineweb_edu_seed44.json#L10)), `fineweb_edu` has 3-seed `seed_std = 0.00052` (larger than `batch_jackknife_se_N15 = 0.00044`, ratio `1.20x`), directly refuting the `1.6x--10x smaller` claim. Also note `run_exp_a2_baselines_modern.py` reuses the same cached batches across seeds (varying only adaptation/Monte Carlo seed, not document shuffling).
- **Concrete Fix:** Report all 3 seeds (`[0.2329, 0.2326, 0.2336]`, `seed_std = 0.00052` vs `batch_jackknife_se_N15 = 0.00044`, and note `seed=44` single-seed jackknife SE is `0.00103`) across `03_experiments.tex`, `results.md`, and `openreview_revision_response.md`; revise the takeaway to state that probe-adaptation/MC seed SD (`0.00006`–`0.00052`) is smaller than or comparable to single-seed batch-jackknife SE (`0.00044`–`0.00065`), and explicitly clarify that the cached batches are held fixed across seeds.

### B2. `montecarlo_fisher_autoregressive` pairs `logits[:, t]` with 1-token-shifted `target[:, t+1]`
- **Files & Lines:**
  - [task2vec.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/task2vec.py#L73-L83) (`get_lm_loss`) and [task2vec.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/task2vec.py#L300-L310) (`montecarlo_fisher_autoregressive`)
  - [02_method.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/02_method.tex#L22-L25)
- **Issue:** `target = torch.multinomial(probs.reshape(-1, vocab), 1).view(bsz, seqlen)` samples `target[:, t]` from `logits[:, t, :]` (the distribution of $x_{t+1} \mid x_{\le t}$). Passing `(logits, target)` into `get_lm_loss` slices `logits[:, :-1, :]` against `target[:, 1:]`, pairing `logits[:, t, :]` with `target[:, t+1]` (sampled from $p_w(\cdot \mid x_{\le t+1})$, one position ahead) rather than `target[:, t]`. Additionally, padded prefix positions (`attention_mask[:, 1:] == 0`) are not masked out of `target` before loss computation, and the `self.bernoulli` branch (`L304`) produces shape `(bsz, seqlen-1, vocab)` that crashes/mismatches in `get_lm_loss`.
- **Concrete Fix:** Compute the MC Fisher loss directly on aligned positions without re-shifting `target`:
  ```python
  shift_logits = logits[:, :-1, :].float()
  shift_target = target[:, :-1].clone()
  shift_target[inputs["attention_mask"][:, 1:] == 0] = self.ignore_index
  loss = F.cross_entropy(shift_logits.reshape(-1, vocab), shift_target.reshape(-1), ignore_index=self.ignore_index)
  ```
  (If existing paper numbers cannot be re-run before deadline, either re-run the revision suite with the aligned Fisher or explicitly disclose this implementation offset and add a unit test in `tests/test_div_coeff_disjoint_and_ci.py`.)

### B3. Matched-baseline document counts, GPT-2 pooling definition, and wall-clock comparisons misstated
- **Files & Lines:**
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L177), [L181](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L181), [L213](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L213)
  - [run_exp_a2_baselines_modern.py](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py#L110), [L119-L127](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py#L119-L127), [L150-L152](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py#L150-L152), [L181-L194](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py#L181-L194), [L213](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py#L213), [L337](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py#L337)
  - [results.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/results.md#L51-L53); [openreview_revision_response.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md#L17)
- **Issue:** Three factual mismatches between `03_experiments.tex` and the executed code:
  1. `03_experiments.tex:177` states `pooled 1,000-document Vendi Score and Renyi Kernel Entropy`, but `run_exp_a2_baselines_modern.py` sets `doc_subsample_per_batch=10` over `N=20` batches = **`200` documents** (`150` for `LB`/`UB`). (The JSON key `*_pooled1000_vendi` is a stale label from an earlier `50x20` plan.)
  2. `03_experiments.tex:177` states `pretrained GPT-2 final-token hidden states`, whereas `compute_gpt2_hidden_metrics` (`L190-L194`) actually computes **mean-pooled non-pad token hidden states**.
  3. Reported baseline wall-clock times (`03_experiments.tex:213`, `results.md:53`, `openreview_revision_response.md:17`) are **not** all measured on `10,240` documents: SBERT/BGE encode `per_batch_cap = 128` (`2,560` docs), GPT-2 embeddings encode `per_batch_cap = 64` (`1,280` docs), and LDA fits `100/batch` (`2,000` docs), while Task2Vec and Distinct-$n$ process all `10,240` docs.
- **Concrete Fix:** Update `03_experiments.tex:177,181,213` (and `results.md`/`openreview_revision_response.md`) to report `pooled 200-document (10/batch) Vendi Score` (`150` for `LB`/`UB`), `mean-pooled GPT-2 last-layer hidden states`, and explicitly disclose the encoded document counts (`2,560` SBERT/BGE, `1,280` GPT-2 emb, `2,000` LDA vs `10,240` Task2Vec/Distinct-$n$) beside the wall-clock timings.

---

## Major

### M1. Pre-training summary statistics (`R^2`, exception count, `44` vs `45` runs, `6.1815` vs `6.15`, `550M` vs `557M`) disagree across text and Appendix Tables 6–8
- **Files & Lines:**
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L18), [L22](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L22), [L311-L313](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L311-L313)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L316), [L364](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L364), [L379-L456](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L379-L456)
  - [main.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/main.tex#L79), [01_introduction.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/01_introduction.tex#L29), [05_discussion.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/05_discussion.tex#L2)
- **Issues:**
  1. **Wrong $R^2$:** `03_experiments.tex:22` claims `average R^2 \approx 0.79 on OpenWebText2 and 0.82 on C4 across the 8 GPT-2 configurations`. Recomputing linear fits over `x = [0.158, 0.168, 0.195]` from Table 8 (`99_appendix.tex:426-456`) gives GPT-2 mean **$R^2 = 0.735$ (OWT2)** and **$0.917$ (C4)** (all 15 configs: `0.662` OWT2 / `0.864` C4).
  2. **Wrong exception count:** `03_experiments.tex:22` lists **three** OWT2 exceptions where PubMed < Mix (`GPT2-51M-328M`, `GPT2-1.5B-180M`, `LLaMA2-7B Run 7`), omitting **two more** in Table 7: `LLaMA2-7B Run 2` (`7.82` vs `7.83`, `L385-386`) and `LLaMA2-7B Run 3` (`7.82` vs `7.84`, `L390-391`) — **5 exceptions total**.
  3. **`44` vs `45` runs:** Five locations claim `44 completed pre-training runs across 15 configurations`, yet Tables 7–8 (`99_appendix.tex:379-456`) list **45** populated rows (7 LLaMA-2 × 3 + 8 GPT-2 × 3 = 45, including `GPT2-810M 2B USPTO` at `L450`).
  4. **Conflicting OWT2 CE for `GPT2-51M (1.31B) USPTO+PubMed`:** Table 6 (`99_appendix.tex:316`) prints **`6.1815`**, whereas Table 8 (`99_appendix.tex:448`) prints **`6.15 (469.1)`**.
  5. **Token-count label drift:** `550M` (`03_experiments.tex:18`, `99_appendix.tex:430`) vs `557M` (`03_experiments.tex:311-313,342`, `results.md:117`, `a6_mmlu_slices.csv`).
- **Concrete Fix:** Update `03_experiments.tex:22` to `average R^2 = 0.74 on OpenWebText2 and 0.92 on C4 across the 8 GPT-2 configurations (0.66 and 0.86 across all 15)` and list all **5** OWT2 exceptions; reconcile `44` vs `45` rows in Tables 7–8 (either state 45 table rows across 15 triplets with 1 unreleased/missing checkpoint, or explain which exact slot is excluded); reconcile `6.1815` vs `6.15`; standardize `550M` vs `557M` (using `557M` to match HF checkpoint IDs or noting rounding).

### M2. Table 1 (`02_method.tex`) and legacy appendix text clash with the revised matched evaluation and lack CI-unit disclosure
- **Files & Lines:**
  - [02_method.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/02_method.tex#L158-L205) (Table 1 `tab:div`)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L143) (Appendix C.4 `appendix:entropy_not_diversity`), [L622](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L622)
- **Issues:**
  1. Table 1's bold caption (`02_method.tex:160`) still claims `"2.7-4.76 times higher than the conceptual lower bound"` using legacy `LB = 0.0525`, contradicting Table 2 (`03_experiments.tex:201`, bug-fixed GPT-2 `LB = 0.1820 [0.1402, 0.2238]`, above USPTO/PubMed) and Section 3.8 item 4.
  2. Table 1 displays legacy naive pair-level margins (`~10^{-5}` mixed with `~10^{-3}`) without stating in Table 1's caption that they are legacy pair-level margins superseded by Table 2's batch-level jackknife CIs.
  3. Table 1's caption (`L165`) describes `Mix2` (a 5-dataset mixture) as `(i.e., 0.77, 0.23)` (a 2-dataset ratio), and its tabular spec `{lccccr}` (`L172`) declares 6 columns for 3 actual columns.
  4. `99_appendix.tex:143` still states `"In Appendix G, our tested Vendi configuration fails an intuitive dataset-ranking check that the diversity coefficient passes"` without qualifying that this was only raw GPT-2 hidden states in legacy Table 5 and without cross-referencing Table 2 (where BGE Vendi $r=0.935$ and SBERT Vendi $r=0.820$ succeed).
- **Concrete Fix:** Add an explicit legacy-run & naive-pair-SE disclaimer to Table 1's caption, soften the `2.7-4.76x LB` headline to cross-reference Section 3.8 / Table 2, fix `Mix2`'s caption to reference the 5-dataset LLaMA-v1 proportions in Appendix J.6, change `{lccccr}` to `{lcc}`, and update `99_appendix.tex:143` to specify "our legacy raw-GPT-2 Vendi configuration" while cross-referencing Table 2.

### M3. Exp A4 (GINC) omits the `K=20` drop and all correlation $p$-values / sample sizes
- **Files & Lines:**
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L254-L256)
  - [openreview_revision_response.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md#L43-L45)
  - [a4_merged.json](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/analysis/a4_merged.json) (`doc_grouped` rows & trends)
- **Issues:**
  1. For `variety`, `03_experiments.tex:255` and `openreview_revision_response.md:43` stop at `K=10` (`0.0537`) and describe the curve as "saturating past K=10", omitting that `K=20` actually drops to **`0.0437 [0.0336, 0.0539]`** (reported honestly in `results.md:85`).
  2. Correlation headlines (`\rho=0.70, \tau=0.60`; `r=0.948, \rho=1.0, \tau=1.0`; `r=-0.928, \rho=-1.0, \tau=-1.0`) omit sample sizes ($n=5, 4, 3$) and $p$-values (`variety` $p_{\rho}=0.188, p_{\tau}=0.233$; `disparity` $p_r=0.052, p_{\tau}=0.083$; `balance` $p_r=0.243, p_{\tau}=0.333$), where small-$n$ tests are not statistically significant at $\alpha=0.05$ (`disparity` $\varepsilon=0.25 \to 0.5$ is `0.03136` vs `0.03140` with overlapping CIs).
- **Concrete Fix:** Explicitly include `0.0437` at `K=20` in `03_experiments.tex:255` and `openreview_revision_response.md:43` (noting non-monotonic dip once $K$ approaches the 24-document cap), and report `(n=5, p=...)`, `(n=4, p=...)`, `(n=3, p=...)` alongside every correlation.

### M4. Three code-level defects in `div_coeff.py`, `lower_upper_div_bounds.py`, and `task_similarity.py`
- **Files & Lines:**
  - [div_coeff.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/div_coeff.py#L125-L131) and [task_similarity.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/task_similarity.py#L403)
  - [div_coeff.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/div_coeff.py#L195-L198) (`cross_diversity_coefficient`)
  - [lower_upper_div_bounds.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/lower_upper_div_bounds.py#L105-L116), [L136-L137](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/lower_upper_div_bounds.py#L136-L137)
- **Issues:**
  1. `stats_of_distance_matrix` (`task_similarity.py:403`) filters `triu[triu != 0.0]`, which silently drops any exact `0.0` off-diagonal distances (e.g., identical batches/LB) and prints 3 noisy debug lines on every call. In `div_coeff.py:125-129`, `div_coeff` comes from `stats_of_distance_matrix` while `div_coeff_jack` from `u_stat_jackknife_ci` (which keeps zeros) is discarded — creating a potential point-estimate vs CI mismatch.
  2. `cross_diversity_coefficient` (`div_coeff.py:195-198`) calls `stats_cross_distance_matrix(..., variance_type='std')` and returns raw pair standard deviation under the misleading key `'cross_div_coeff_ci'`.
  3. `gen_ub_seq` (`lower_upper_div_bounds.py:105-116`) is missing an `else:` after `if i == 0: input_ids.append(random_token_id)`, so `i == 0` appends **two** tokens (producing `max_length` non-pad tokens instead of `max_length - 1` + pad like `gen_lb_seq`), and `get_ub_ds` (`L137`) ignores its `max_length` argument when calling `gen_ub_seq(tokenizer)`.
- **Concrete Fix:** Use `np.triu_indices_from(distance_matrix, k=1)` in `stats_of_distance_matrix` (and return `div_coeff_jack` as `'div_coeff'` in `get_diversity_coefficient`); implement a valid two-sample batch-level CI for `cross_diversity_coefficient` (or rename the key to `'cross_div_coeff_pair_std'`); add `else:` in `gen_ub_seq` and pass `max_length=max_length` in `get_ub_ds`; cover all three in `tests/test_div_coeff_disjoint_and_ci.py`.

### M5. Broken LaTeX cross-reference and stale appendix table numbers in `openreview_revision_response.md` / `results.md`
- **Files & Lines:**
  - [openreview_revision_response.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md#L22), [L34](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md#L34)
  - [04_related_work.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/04_related_work.tex#L1)
  - [results.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/results.md#L16)
- **Issue:** `openreview_revision_response.md:34` cites `Section~\ref{sec:related_work}`, which does not exist (`04_related_work.tex:1` has `\section{Related Work}` without `\label{sec:related_work}`). Both `openreview_revision_response.md:22` and `results.md:16` refer to `"Tables 3–5"` / `"Table 3"` / `"Table 4"` for the appendix pre-training tables, which shifted to **Tables 6–8** in the compiled PDF after Tables 2–4 were added to `03_experiments.tex`.
- **Concrete Fix:** Add `\label{sec:related_work}` to `04_related_work.tex:1` (in both TMLR and DMLR), replace raw `\ref{...}` macros in `openreview_revision_response.md` with resolved section/table/figure numbers before pasting to OpenReview, and update `"Tables 3–5"` to `"Appendix Tables 6–8"` (or note "formerly Tables 3–5").

### M6. DMLR build float overflow on Table 8 (`258.3 pt` too tall)
- **Files & Lines:**
  - [00_dmlr_beyond_scale.log](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/DMLR_2026_BeyondScale/00_dmlr_beyond_scale.log) (`LaTeX Warning: Float too large for page by 258.33183pt on input line 462`)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/DMLR_2026_BeyondScale/99_appendix.tex#L404-L462)
- **Issue:** Un-commenting the 4 GPT-2 configurations expanded Table 8 (`tab:div_vs_ce_val_cont`) to 33 data rows, overflowing the DMLR 11pt page height by 258pt.
- **Concrete Fix:** Split Table 8 into LLaMA-2 (Runs 1–7) in `tab:div_vs_ce_val` and GPT-2 (8 configs) in `tab:div_vs_ce_val_cont` with `\small` / `\renewcommand{\arraystretch}{0.92}` so both tables fit cleanly in both TMLR and DMLR.

---

## Minor

### m1. Single rounding mismatch in Table 2 (`FineWeb-Edu` `GPT-2 Vendi`)
- **Files & Lines:** [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L193), [results.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/results.md#L30) vs [a2_matched_baselines.csv](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/analysis/a2_matched_baselines.csv#L12)
- **Issue:** `gpt2_emb_vendi_pool = 1.027489` rounds to **`1.027`** at 3 decimals, printed as `1.028`.
- **Concrete Fix:** Change `1.028` to `1.027` in `03_experiments.tex:193` (TMLR + DMLR) and `results.md:30`.

### m2. Unexplained third set of diversity numbers in GPT-4o section (`03_experiments.tex:152`)
- **Files & Lines:** [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L152-L158)
- **Issue:** Lists `C4 (0.208), WikiText-103 (0.207), OpenWebText (0.199), BookCorpus (0.160)` without explaining why these differ from both Table 1 (`0.2374, 0.2140, 0.222`) and Table 2 (`0.2392, 0.2277, 0.2411`—where OpenWebText > C4, matching GPT-4o's 4/6 preference for OpenWebText!).
- **Concrete Fix:** Add one parenthetical sentence specifying the batch size/sampling setup used for the GPT-4o reference values (and noting that under disjoint batching in Table 2, OpenWebText and C4 are within `0.002` with overlapping CIs).

### m3. Statistical nuances & missing CI disclosures (Exp A3 paired corpus, Table 4 slice CIs, Appendix I)
- **Files & Lines:**
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L238) (`jackknife p=0.0015` -> actually jackknife Wald $Z$-test; `two_sample_u_stat_diff` treats regroupings of the exact same `10,240` docs as independent samples rather than paired)
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L301-L337) (Table 4 omits per-slice 95% CIs available in [a6_mmlu_slices.csv](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/analysis/a6_mmlu_slices.csv#L1-L21), and omits noting `810M-2B USPTO` is absent from the 20 released GPT-2 checkpoints)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L622) (legacy Figure 12 caption cites `"95% confidence intervals ... so small that they do not show"` without noting they are legacy pair-level intervals)
  - [div_coeff.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/div_coeff.py#L58-L60) (`sample_disjoint_batches` silently falls back to overlapping per-batch sampling when `not streaming and n_total < num_batches * batch_size`)
- **Concrete Fix:** Clarify `"two-sample jackknife Wald p=0.0015 (treating reshuffled batches as independent)"` in `03_experiments.tex:238`; note per-slice 95% CI half-widths (`~0.06–0.11`) and missing `810M-2B USPTO` in Table 4's caption; add a legacy pair-level CI note at `99_appendix.tex:622`; emit a warning or raise if `sample_disjoint_batches` cannot form disjoint batches.

### m4. Structural / cross-reference clutter in `99_appendix.tex` and duplicate BibTeX entries
- **Files & Lines:**
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L636) (`Figure~\ref{fig:batchsize_network_experiments} (left)` should be **`(right)`** for random vs pretrained probes)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L787-L793) (orphaned raw `OpenWebtext:` bullet-style note pasted at the bottom of Appendix K, duplicating Appendix D `L222-L226`)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L262-L263) (orphaned 2-sentence `Figure 1` pointer at the bottom of Appendix F after commented-out `\section{Pipeline...}`)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L549), [L587](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L587) (repo-internal paths `experiments/` and `experiments/07_matched_subset_margin` in double-blind PDF)
  - [dmlr_bib_refs.bib](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/dmlr_bib_refs.bib) (two duplicate works cited under separate keys, appearing twice in References: `curse_low_div` + `diversity` -> Miranda et al. 2022a/b; `mirage` + `schaeffer2023emergent` -> Schaeffer et al. 2023a/b)
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L381), [L390-L396](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L390-L396), [L416-L422](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L416-L422) (11 LLaMA-2 rows have printed `PPL` ~0.5%–0.9% above `exp(CE + 0.005)`, consistent with truncated 2-decimal CE rather than rounded CE; worth a 1-phrase note in Table 7's caption)
- **Concrete Fix:** Fix `(left)` -> `(right)` at `L636`; remove orphaned blocks at `L787-L793` and `L262-L263`; replace `experiments/07_matched_subset_margin` with `"the accompanying supplementary code/logs"`; deduplicate the two BibTeX pairs across `.tex` citations and `.bib`.

### m5. Remaining causal/overclaiming language & typos
- **Overclaiming / Causal phrasing:**
  - [01_introduction.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/01_introduction.tex#L10): `"diverse data is high quality data"` -> qualify as `"data diversity is one key facet of data quality"`.
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L163): `"isolate diversity's effect"` -> `"control for two candidate confounders"`.
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L579), [L589](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L589): `"The diversity effect"`, `"the benefit of pre-training data diversity"` -> `"the diversity association"`.
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L849), [L864](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L864), [L875](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L875), [L896](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L896): `"FIM exactly approximates"` (oxymoron), `"our conjecture extends the results to models of all sizes"`, `"Diversity is essential because it promotes learning-to-learn (a surrogate for General Intelligence)"` -> tone down to match Section 5's calibrated framing.
- **Typos:**
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L59): `"+0.04-0.1 (Figure~\ref{fig:concat_div}) that of"` -> `"+0.04--0.1 higher than (Figure~\ref{fig:concat_div}) that of"`.
  - [03_experiments.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/03_experiments.tex#L113): `"GINC dataset synthetic language dataset"` -> `"GINC synthetic language dataset"`.
  - [99_appendix.tex](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L7) (`"is captures"` -> `"captures"`), [L10](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L10) (`"is the a 2nd-order"` -> `"is a second-order"`), [L80](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L80) (`"it's"` -> `"its"`), [L82-L83](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L82-L83) (`"observing at"`, `"the outlier were"` -> `"observing"`, `"the outliers were"`), [L104](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L104) (`"inherit"` -> `"inherent"`), [L118](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L118) (`"in uncomputable"` -> `"is uncomputable"`), [L198](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L198) (`"extensively deduplication"` -> `"extensive deduplication"`), [L237](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L237) (`"as opposed similarity"` -> `"as opposed to similarity"`), [L902](file:///Users/brandomiranda/beyond-scale-div-coeff/paper_latex/TMLR_2026_BeyondScale/99_appendix.tex#L902) (`"(could) boosts"` -> `"could boost"`).
  - [lower_upper_div_bounds.py](file:///Users/brandomiranda/beyond-scale-div-coeff/src/diversity/lower_upper_div_bounds.py#L86): docstring for `gen_ub_seq` says `"lower bound"`.

---

## Verified / Passing Checks
- **Pytest:** `pytest -v tests/test_div_coeff_disjoint_and_ci.py` -> **3/3 passed** (`2.86s`).
- **TMLR `main.pdf` double-blind anonymity:** **Pass** (`Anonymous authors`, empty PDF metadata author/title, `\acks{}` suppressed, zero author/Stanford/Koyejo/UDACA/GitHub/W&B/OpenReview leaks across body and appendix; bibliography self-citations are third-person).
- **TMLR vs DMLR shared-file parity:** **Pass** — all 11 shared `.tex`/`.bib`/`.sty` files and all 30 files in `plots/` are byte-identical (SHA-256 verified).
- **Programmatic table cross-checks:**
  - Table 2 (`03_experiments.tex:189-202` vs `a2_matched_baselines.csv`): 12/13 rows exact; 1 rounding diff (`m1`).
  - Table 3 (`03_experiments.tex:272-281` vs `a5_merged.json`): **100% exact** (all 24 probe-corpus CIs and all 9 correlations).
  - Table 4 (`03_experiments.tex:311-336` vs `a6_mmlu_slices.csv` / `a6_merged.json`): **100% exact** (all 20 checkpoints, 5/5 non-duplicate triplets, parameter counts, and `wte` SHA-256 prefixes).
  - GPT-4o (`03_experiments.tex:156-158` vs `gpt4_annotations.csv`): **100% exact** (`26/30 = 86.7%`, Wilson 95% CI `[70.3%, 94.7%]`, Cohen's $\kappa = 0.7345$, all 4 disagreements on C4 vs OpenWebText).
  - Exp A3 (`03_experiments.tex:238` vs `a3_merged.json`): **100% exact** on all means, CIs, and diffs.
