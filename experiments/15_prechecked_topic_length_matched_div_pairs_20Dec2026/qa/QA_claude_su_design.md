**Verdict: APPROVE WITH CHANGES.** The core of the design is right: topic-matched pairs, a Task2Vec gate with an independent confirmation before any training, and analysis at the pair level. But four problems block the protocol as written.

I checked the draft against the local files in `/Users/brandomiranda/bsdc_exp15_stage/`: `diag.json`, `subsets_meta.json`, `feas.py` and `diag_clusters.py`. Some figures in your diagnosis section are not in those files and I could not verify them: 0.1917, the median pair distances 0.188 vs 0.172, the batch 17 Hessian norm of 52, and 0.1876.

## 1. Is it a clean test of H1? Confounds

**Fatal as written (fix before committing):**

- **F1. The two arms share two-thirds of their documents.** Each domain pool is 60.0M tokens (59,999,330 for the US patent text, USPTO; 59,999,783 for PubMed). Six folds give about 10M tokens per fold. If both arms take 7.5M from a 10M fold, they share 5.0M tokens, which is 0.667 of each arm. The only difference is the innermost quarter versus the outermost quarter. That weakens the manipulation, makes the 0.012 gate harder to pass, and the draft never says it.
- **F2. The backups can't be built.**
  - "Nearest 50%" of a 10M fold is 5M tokens, which is less than the fixed 7.5M unique-token budget.
  - Backups also mix different contrasts (central vs random, random vs peripheral) into one t-test.
  - Nothing stops one fold contributing two non-independent pairs.
- **F3. Document length is not controlled.** Your own diagnosis names length as the variable that drove Task2Vec in Exp 14: LOW0 had shorter documents and higher diversity. Distance to the TF-IDF (term frequency–inverse document frequency) centroid usually tracks length and oddness. Shorter documents also mean more end-of-text boundaries per 512-token window, which changes both the probe's measurement and what the language model learns. Without matching on length, a Task2Vec gap and any cross-entropy (CE) difference could both just be boundary density.
- **F4. The decision rule overlaps.** This is covered in section 3.

**Acceptable caveats (measure before training, report, and scope the claim):**

- **Lexical entropy, rare-token rate and typicality or quality.** Peripheral documents being atypical is partly what diversity means here.
- **Near-duplicates.** Central documents in a cluster are more likely to be template near-duplicates, which quietly shrinks the real unique-token budget of the LOW arm. Deduplication is recommended; at minimum report the 13-gram duplicate rate.
- **Closeness to the evaluation text.** Peripheral documents may be more like general English. Measure this on **C4 and WikiText-103 train samples, not validation.**
- **The rest:** shared clustering, one domain pair, small scale, and results specific to one probe.

**Evidence against the primary construction in Exp 14's own numbers:**

- In draw 0, LOW0 had the *lowest* mean distance to its centroid but the *highest* Task2Vec diversity:
  - USPTO: 0.267 vs 0.286 for HIGH0.
  - PubMed: 0.242 vs 0.315.
- In draw 1, distances were equal (0.287 vs 0.285; 0.318 vs 0.314) and the gap was +0.0096.
- Cluster choice confounds this. Still, TF-IDF centroid distance is another proxy, which is exactly what your "lesson" says not to rely on. There is a real chance no pair passes the gate.

**Errors in the diagnosis section:**

- `diag_clusters.py` re-fits k-means with `n_init=5`, so it is **not** the Exp 14 clustering. The cluster totals match but individual clusters differ by up to 749,130 tokens (USPTO) and 744,584 (PubMed).
- Under the real Exp 14 labels, LOW0 used only clusters {3, 12, 15}. Its cluster entropy is therefore at most ln 3 ≈ 1.10 nats, not the 1.31 reported.
- The "lexically richer" claim only holds for USPTO. For PubMed, LOW0 has *lower* unigram entropy (7.49 vs 7.53) but more distinct tokens (39.5k vs 36.4k).

## 2. The pre-training gate

- **≥ 0.012 in both screening and confirmation:** keep it, and cite where it comes from (Exp 14's pre-registration). Also report the screening-minus-confirmation differences as an estimate of window-sampling noise.
- **Replace "non-overlapping per-arm 95% CIs"** with a 95% bootstrap confidence interval (CI) on the *gap* (HIGH − LOW) that excludes 0. Resample *batches*, not batch pairs. Reasons:
  - Overlapping CIs are not a test.
  - Each batch appears in 19 of the 190 pairs, so a pair-level bootstrap understates the error.
  - The two arms share documents, so they are correlated.
  - If the pipeline saves batch embeddings, compute this afterwards without modifying the pipeline.
- **Use a new probe seed for confirmation as well** (for example 1042), not only a new window seed. Otherwise the confirmation is not independent of the probe's own geometry.
- **The Jensen–Shannon (JS) topic check (≤ 0.02 bits, k = 16) passes almost automatically,** because cluster shares are matched by construction. Keep it as a sanity check and add:
  - Length balance: absolute standardized mean difference of log document length ≤ 0.1 in each domain. This is the usual matching-balance threshold (Austin 2009).
  - JS at k = 64, reported but not gated. `feas.py` already fits k = 64.
- **Pin the cluster-label file by hash and never re-fit.** MiniBatchKMeans results depend on `n_init` and on the scikit-learn version.

## 3. Sample size and decision rule

**Power** (paired t-test, two-sided α = 0.05; d = mean Δ ÷ standard deviation of Δ across pairs):

| Pairs (n) | d = 1.0 | d = 1.5 | d = 2.0 | Smallest one-sided sign-test p |
|---|---|---|---|---|
| 4 | 0.29 | 0.53 | 0.75 | 0.0625 (can never reach 0.05) |
| 5 | 0.40 | 0.71 | 0.91 | 0.031 |
| 6 | 0.51 | 0.83 | 0.97 | 0.016 |

- With one seed per arm, the spread of Δ is at least √2 × the seed-to-seed spread. If that seed spread is 0.01 nats, six pairs reliably detect only effects of about 0.02 nats or more.
- Six pairs is just adequate. Four pairs almost always ends AMBIGUOUS, because a CI half-width near ±0.02 makes NOT SUPPORTED unreachable. Say so in the protocol, or design for 6.

**The rule overlaps.** A C4 CI inside (0, 0.02) with a positive WikiText mean satisfies both SUPPORTED and NOT SUPPORTED. The clause "mean < 0 with CI excluding 0" is redundant, since its upper bound is already below 0.02. Rewrite as:

- **SUPPORTED:** gate passes, C4 CI lower bound > 0, and mean WikiText Δ > 0. If the CI upper bound is below 0.02, label it "below the smallest effect of interest".
- **NOT SUPPORTED:** gate passes, C4 CI lower bound ≤ 0, and CI upper bound < 0.02.
- **AMBIGUOUS:** everything else.

Also cite a source for 0.02 nats, ideally at least 2× the seed-to-seed spread from Exp 14 if those runs exist; otherwise call it a judgment call.

## 4. Leakage and selection

- **No evaluation data enters selection.** Keep it that way: all closeness diagnostics should use train samples.
- **Regression to the mean** from picking folds by their screening value is handled by the confirmation step. Report the *confirmation* value as the size of the manipulation, and use it in the Spearman correlation.
- **The gate amplifies confounds.** Folds pass because something drives Task2Vec in this probe (length, boundary density, rare tokens, junk). That is why the balance checks belong *in* the gate.
- **Using the same training seed (0) for every pair** ties all pairs to one initialization, so the CI does not generalize over seeds. Use seed j for both arms of pair j.
- **Disclose earlier exploration.** `feas.py` and `diag_clusters.py` ran before pre-registration. Neither used Task2Vec or CE, so it's acceptable, but the protocol should say so.

## 5. Changes required for approval

1. **Folds and budget:** use 5M unique tokens per domain, 6 disjoint 10M folds, and split each stratum in half by token count (LOW = nearer half, HIGH = farther half). Arms become fully disjoint and n = 6. Each domain is then seen 5 times instead of 3.3, equally for both arms. If keeping 7.5M matters more, state the shared 5M core (two-thirds of each arm) instead.
2. **Strata:** cluster × document-length quintile (quintiles taken over the whole pool), plus the length-balance gate from section 2.
3. **Clustering:** pin the Exp 14 label file by hash and correct the diagnosis (re-fit labels; PubMed lexical numbers).
4. **Gate:** bootstrap CI on the gap, resampling batches; confirmation with a new window seed *and* a new probe seed.
5. **Backups:** drop b1 and b2; allow at most one pair per fold. Optionally pre-register a fallback, run only if fewer than 4 pairs pass and still before training: embed small groups of documents (matched on topic and length) with the same probe, then build HIGH by picking the most spread-out groups and LOW by picking the groups nearest the fold's centre. Then confirm as above.
6. **Training seed:** seed j and the same data-order seed for both arms of pair j.
7. **Decision rule:** the rewrite in section 3, with a cited source for 0.02 nats.
8. **Diagnostics table before training:**
   - document length and end-of-text tokens per window;
   - unigram entropy, distinct tokens and rare-token rate;
   - 13-gram duplicate rate;
   - JS at k = 64;
   - unigram CE of C4 and WikiText *train* samples under each arm.

   Pre-register one wording rule: any confound whose direction matches Δ in every trained pair is named in the verdict.
9. **Two commits on main:** the protocol before screening, then every gate value (including failed and reversed pairs) before any training.

**Next steps:**
- [p 9/10] Apply changes 1–7, which are the blocking fixes.
- [p 8/10] Apply 8–9.
- [p 5/10] Pre-register the fallback in 5 and deduplicate the pool.

Reviewer: Claude Opus 5.5, 1 model, 1 stage (one of the four mega-QA reviewers). I edited no files.

**TLDR-end:** [Exp 15: pre-registration mega-QA] APPROVE WITH CHANGES. Four blockers: the arms share two-thirds of their documents, the backups don't fit the token budget, document length is uncontrolled, and the decision rule overlaps. Nine exact changes are listed above.
