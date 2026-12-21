# Exp 15: Task2Vec-gated, topic- and length-matched within-topic diversity pairs at fixed composition and budget (20 Dec 2026)

**Status: PRE-REGISTERED. Committed to main BEFORE any Exp 15 Task2Vec value or training run exists.**
Context: Brando, 20 Dec 2026: "do just 1 important experiment, that's enough."
Exp 14 A1 (9eeccf7) was AMBIGUOUS because its k-means manipulation failed its pre-registered check:
div(HIGH) - div(LOW) = -0.0193 (draw 0, inverted) and +0.0096 (draw 1, below 0.012). Codex and Gemini both
recommended pre-registering ~6 fresh, topic-matched subset pairs and verifying a Task2Vec gap >= 0.012
BEFORE training any language model. This experiment does that.

## Why the Exp 14 manipulation failed (diagnosis from existing Exp 14 artifacts)
- The LOW arms did concentrate on fewer TF-IDF clusters (LOW draws used clusters {3,12,15} and {0,9,1}), so the
  clustering worked as a topic filter, but cluster concentration does not control Task2Vec diversity.
- LOW0 had the highest Task2Vec diversity (0.1917). Its pairwise batch distances are uniformly higher (median pair
  0.188 vs 0.172 for HIGH0). Dropping its most deviant batch (batch 17, Hessian norm 52 vs ~23) only lowers it to
  0.1876, so the inversion is not an outlier artifact.
- LOW0 also had a LOWER mean distance to its cluster centroids than HIGH0 (USPTO 0.267 vs 0.286; PubMed 0.242 vs
  0.315), so TF-IDF centroid distance is not a reliable proxy for Task2Vec either.
- Lesson: do not rely on a proxy to set diversity. Measure Task2Vec on every candidate and admit a pair only if an
  independent confirmation measurement shows the gap, while matching topics and document length within each pair.
- Disclosure: before this registration, CPU-only construction checks were run on the Mac (cluster diagnostics on the
  Exp 14 subsets, token-capacity checks, and topic/length balance of the candidate pairs). None computed Task2Vec or
  any language-model loss. They led to 20 length bins and 4.8M unique tokens per domain.

## Hypothesis H1 (unchanged in substance)
At fixed model, parameter count, training-token budget, domain composition (p = 0.5 USPTO/PubMed), unique-token
budget, topic composition and document-length distribution, higher token-window Task2Vec diversity gives lower
held-out CE on C4 (primary) and WikiText-103 (secondary). Because pairs are admitted by a Task2Vec gate, the
inference is about these screened, topic- and length-matched pairs.

## Design
Model, optimizer and training budget as in Exp 14 A1: GPT-2 6L/512d/8h (44.9M params), 50M training tokens
(1,525 steps, batch 64 x 512, micro-batch 16 x 4 gradient accumulation), p = 0.5. Eval sets are the Exp 14 files
(C4 val primary, WikiText-103 val secondary, in-domain USPTO/PubMed val descriptive).
Unique-token budget: **4.8M per domain (9.6M per arm)**, so both arms of a pair are disjoint and each of the 6
pairs uses disjoint documents (6 folds x ~10M tokens per domain). Each arm's unique tokens are seen ~5.2 times.

### Candidate construction (prep_pairs.py, sha256 ebd5dd15...)
Per domain, refit the Exp 14 clustering code (k = 16 MiniBatchKMeans, n_init 5, seed 0, on sublinear TF-IDF over
GPT-2 ids -> SVD-100) and pin the labels by file hash (labels_uspto.npy sha256 30527dd9..., labels_pubmed.npy
9bcbdda9...). Documents are split into 6 disjoint folds, stratified by cluster x document-length bin (20
equal-frequency bins over the domain pool), fold seed 1500.
Within each fold x stratum, documents are ordered by cosine distance to their cluster centroid and split by token
mass into a nearer half and a farther half (the document crossing the midpoint goes to the nearer half).
- LOW_j = nearer halves of fold j; HIGH_j = farther halves of fold j (each shuffled with seed 2000+j and truncated
  to 4.8M tokens per domain).
Both arms therefore have the same cluster composition and similar length distributions; they differ in whether
documents are typical or peripheral members of their topics. There are no backup constructions.
Construction-time balance (CPU, no Task2Vec): JS divergence of cluster shares <= 0.0002 bits in every pair and
domain; |SMD| of log doc length 0.060-0.067 (USPTO) and 0.030-0.037 (PubMed); all 24 arm files exactly 4.8M tokens.

### Task2Vec measurement
Unmodified Exp 11 A2 pipeline (run_exp_a2_baselines_modern.py --skip_baselines, GPT-2 probe, 20 batches x 512),
on 10,240 decoded 512-token windows sampled from the arm's own p = 0.5 training stream, as in Exp 14 A1.
- Screening: window seed 7, probe seed 42 (as Exp 14).
- Confirmation: window seed 1007 (fresh windows) and probe seed 1042.

### Pre-training gate (gate.py; mandatory, evaluated and committed BEFORE any LM training)
Pair j passes iff all hold:
1. screening gap div(HIGH_j) - div(LOW_j) >= 0.012;
2. confirmation gap >= 0.012;
3. the confirmation two-sided 95% CI of the gap, gap +/- 1.96*sqrt(se_jack_HIGH^2 + se_jack_LOW^2) (batch jackknife
   SEs from the pipeline), has lower bound > 0;
4. topic match: JS divergence (base 2) of k = 16 cluster-token shares <= 0.02 bits in each domain;
5. length match: |SMD| of log document length <= 0.10 in each domain;
6. both arms have exactly 4.8M tokens per domain.
All 6 pairs are measured and reported, including failed or reversed ones. Every pair is confirmed once; there is no
re-selection.
- If >= 4 pairs pass: train exactly the passing pairs.
- If < 4 pairs pass: do NOT train; verdict = AMBIGUOUS (manipulation gate failed).

### Training
One seed per pair: both arms of pair j use training seed j (init and data order). At most 12 runs.

## Pre-registered analysis (analyze_exp15.py)
Delta_j = CE(LOW_j) - CE(HIGH_j) on C4 val (positive = higher diversity, lower CE); n = number of trained pairs.
Report every Delta_j, mean, SD, two-sided t_(n-1) 95% CI, number of positive pairs, and the one-sided exact sign
test (descriptive). Same for WikiText-103. Descriptive: in-domain val; Spearman rho between confirmation div and
C4 CE across trained arms; per-arm diagnostics (doc length, EOT tokens per window, unigram entropy, distinct
tokens, 13-gram duplicate rate).
0.02 nats is the smallest effect of interest, carried over from the Exp 14 A1 equivalence margin. It is a judgment
call inherited from Exp 14, not derived from seed noise (Exp 14 A1 same-arm seed differences were <= 0.053 nats on C4).

## Decision rule (fixed now; mutually exclusive)
- **SUPPORTED**: gate passed (>= 4 pairs), C4 t CI lower bound > 0, and mean WikiText-103 Delta > 0.
  If additionally the C4 CI upper bound < 0.02, label it "SUPPORTED but below the smallest effect of interest".
- **NOT SUPPORTED**: gate passed, C4 CI lower bound <= 0, and C4 CI upper bound < +0.02 nats.
- **AMBIGUOUS**: gate failed, or anything else (including C4 CI lower bound > 0 with mean WikiText Delta <= 0).
Wording rule: any reported diagnostic confound whose direction matches Delta_j in every trained pair is named in
the verdict as a competing explanation.
Known caveats: one domain pair; small model at 50M tokens; typical vs peripheral documents may differ in
duplication, lexical entropy or similarity to web text beyond diversity; one probe; pairs share the clustering.
