1. **`INCONCLUSIVE` is correct** in `~/beyond-scale-div-coeff/experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/` ([PROTOCOL.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/PROTOCOL.md), `d005d97`) for *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* (Transactions on Machine Learning Research/TMLR #10746).
`CONFIRMED` fails: `gpt2_8` (`n=8`) PubMed Abstracts (`PubMed`) minus United States Patent and Trademark Office (`USPTO`) cross-entropy (`CE`, nats) on Colossal Clean Crawled Corpus (`C4`) spans `0` (`-0.0654 [-0.1507,+0.0002]`, `5/8` negative, exact binomial `p-val=0.7266`; `PubMed>USPTO` in `3/8` triplets, `3/6` HuggingFace/`HF` pairs).
`REFUTED` fails: fixed-effects (`FE`) slopes and `Mix−best` `C4` confidence intervals (`CI`s, `-0.1506 [-0.1827,-0.1187]`, `p-val=0.0078`) lie `<0`.

2. **Four anti-conservative choices in `~/bsdc_exp13_xfer/` ([analysis_exp13.py](file:///Users/brandomiranda/bsdc_exp13_xfer/analysis_exp13.py)):**
(a) `G=8` percentile bootstraps omit `sqrt(8/7)` and `t_7` quantiles (~23% narrow); exact `t_7` `CI`s push OpenWebText2 (`OWT2`) `Mix−best` (`[-0.1855,+0.0024]`, `p-val=0.0547`) and `PubMed−USPTO` (`[-0.4697,+0.0197]`, `p-val=0.0662`, `-0.88` `1.5B` outlier) across `0`.
(b) `all15` pools dependent runs (`3/8` `GPT2-51M`; `7/15` `LLaMA2-7B`), inflating `15/0` sign tests (`p-val=6.1e-5`).
(c) Fixed diversity (`div`) locks `sxx` (`1.856e-4`), making `A1` `47.4(Mix−USPTO)+9.1(PubMed−USPTO)` without Task2Vec jackknife standard error (`SE~0.0006`).
(d) `A5`’s `20,000`-doc negative log-likelihood (`NLL`) bootstrap (`±0.005`) omits `>15x` seed standard deviation (`SD~0.08–0.15`).

3. **"Eval-domain coverage" is too narrow; the confound is multi-source mixture regularization vs. Task2Vec `div`.**
In `~/bsc_div_13dec/` ([ce_slices_remote.csv](file:///Users/brandomiranda/bsc_div_13dec/ce_slices_remote.csv)), `97.8%` (`19,567/20,000`) of `C4` is non-medical/non-patent (`NEITHER`), yet `Mix` beats singletons by `0.14–0.21` nats and beats `PubMed` on `C4-MED`/Massive Multitask Language Understanding (`MMLU`) Medical (`5/5`, `~/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/` [results.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/results.md)), while BAAI General Embedding (`BGE`) Vendi and `Distinct-1/2` disagree.
**Honest claim:** *At sub-convergent budgets, a 50/50 mixture lowers web `CE` (`8/8` GPT-2 `C4` configs), single-domain `div` fails (`5/8`), accuracy is null, and three corpora cannot isolate Task2Vec.*

4. **No — `CE=α+β·div+γ·p` in `~/beyond-scale-div-coeff/experiments/14_same_support_div_sweep_fixed_budget_13Dec2026/` ([exp14.tgz](file:///Users/brandomiranda/bsdc_exp13_xfer/exp14.tgz)) fails identification:**
(a) On symmetric proportion `p∈{.10,.25,.50,.75,.90}`, concave `div(p)` gives linear variance inflation factor `VIF(div,p)≈2.2` (`VIF>10` never fires!) yet `VIF>100` against `p(1−p)`, Shannon `H(p)`, and token scaling `(1−p)^−α+p^−α` (convex `CE(p)`, zero Task2Vec effect).
(b) Resampling `5` arms in 3-parameter ordinary least squares (`OLS`, degrees of freedom/`df=2`) picks `≤2` unique arms (singular!) in **`9.75%` (`975/10,000`)**—pinning `lstsq` `β*≈0` above `97.5%` (~`0%` power); `df=0` in `47.3%`.
(c) **Bug:** `train_eval.py` mixes `p` by **tokens**, `prep_data.py` by **documents** (`USPTO` `671` vs `PubMed` `294` tokens/doc).
**Fix (2 A4000 graphics processing units/`GPU`s, ~7h):** Train **`8` fixed `p=0.50` Pile mixtures** (`2` seeds×`50M` tokens) using token-window Task2Vec.

5. **No — Exp 14’s rule invites false `SUPPORTED` scientifically yet forces `AMBIGUOUS` technically.**
Against linear `γ·p`, power-law token scaling (`(1−p)^−0.2+p^−0.2`, no Task2Vec effect) makes heteroskedasticity-consistent (`HC3`, `df=7`, `h_ii=0.41`) yield `CI<0` in `54%–100%` (`σ=0.015–0.005`); `P2` checks only `β<0`.
Conversely, `9.75%` singular bootstrap draws force `AMBIGUOUS` unless filtered, and `NOT SUPPORTED` conflates `df=2` noise with nulls.

6. **arXiv preprint:** **GO-AFTER-FIXES** — Strong audit/methodology paper (`Exp 11`) after switching `Section 3.1`/`Figure 2` to clean `div` (`0.1609/0.1729/0.1799`) and `Exp 13` `INCONCLUSIVE`.
**Stanford Digital Repository (`SDR`) deposit:** **GO-AFTER-FIXES** — Deposit once `Tables 8–9` provenance, `204M`/`810M` `HF` checksum exclusions, unverified `Section 3.6` constants, and `Exp 11`/`13` code are bundled.
**`TMLR` #10746 resubmission:** **GO-AFTER-FIXES** — Viable only as a variability diagnostic: drop causal/"quality" `CE` claims, report `t_{G-1}` `Exp 13` `CI`s, omit `Exp 14`’s sweep.

OVERALL: GO-AFTER-FIXES — (1) Replace Exp 14’s `p(1−p)`-confounded sweep (`9.75%` singular bootstrap, doc-vs-token `p` bug) with ~`8` fixed `p=0.50` Pile mixtures + token-window Task2Vec; (2) Use `t_{G-1}` `CI`s and clean `div` in Exp 13/Section 3.1; (3) Scope TMLR #10746 to probe-conditioned variability and 2-domain mixing.

- `[p 8/10]` Retarget queued Exp 14 on `mercury2` from the `p(1−p)`-confounded, doc-vs-token-skewed sweep.
- `[p 8/10]` Update `analysis_exp13.py`/`Section 3.1` to clean `div`, `t_7` `CI`s, and `INCONCLUSIVE`.
- `[p 6/10]` Bundle `Exp 11`/`13` provenance and checksum audit for arXiv/`SDR`.

**TLDR-end:** `[beyond-scale-div-coeff: Exp 13 & Exp 14 mega-QA]` Exp 13 is `INCONCLUSIVE` (`t_7` `CI`s miss two `OWT2` gates); Exp 14’s `CE~div+p` sweep is `p(1−p)`-confounded (`VIF>100`), `9.75%` singular, and doc-vs-token skewed (`GO-AFTER-FIXES`).
