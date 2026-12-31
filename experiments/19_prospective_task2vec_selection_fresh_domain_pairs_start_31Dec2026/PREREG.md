# Experiment 19 preregistration — Prospective Task2Vec selection on fresh domain pairs, 12-31-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/PREREG.md>

**TLDR:** If we choose training data by the highest Task2Vec diversity coefficient, does held-out loss beat random selection and a cheap lexical baseline? Domain exposure, token budget and passage length are matched exactly. The test uses four Pile domains that no earlier experiment touched. The Task2Vec separation must also reproduce on independent draws.

## Freeze and scope

As of 12-31-2026, before downloading, scoring or training anything for Experiment 19, no Experiment 19 data or outcome exists. Commit this file before any data step and keep it unchanged afterwards. Any deviation goes in `results.md`, labelled as a deviation, never back into this file. This study is the #1 blocker named in the [12-30-2026 assessment](../../docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-30-2026.md). It runs at a small scale (a 6-layer model, about 0.26 million training tokens per candidate) because of the 90-minute budget. The conclusion is limited to that scale.

**Deviation from the blocker text, decided before data.** The blocker asked to match topic and unigram statistics. [Experiment 15](../15_prechecked_topic_length_matched_div_pairs_20Dec2026/results.md) matched them and the coefficient manipulation failed in 0/6 pairs. Here domain exposure, token budget and length are matched exactly, and topic coverage varies by design. Unigram entropy competes directly as a selection rule (H2) and appears as a covariate (H3). This tests whether Task2Vec adds anything beyond a cheap lexical statistic. It does not test diversity at fixed topic.

**International Conference on Machine Learning (ICML) 2027 p-hacking form answer.** All hypotheses, statistics, multiplicity corrections and decision rules for this experiment were fixed in this file and committed before any of its data was downloaded or scored. No interim looks or optional stopping. Retrospective analyses elsewhere in the paper are not claimed as preregistered. No public anonymous registration URL exists for this experiment. See the [conference guidance](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/). No human subjects, model judges, prompts or generated annotations are involved.

## Data (fixed before download)

- **Domains**, all from the Hugging Face parquet conversion of The Pile (`https://huggingface.co/datasets/EleutherAI/pile/resolve/refs%2Fconvert%2Fparquet/`), first file only, rows in stored order:
  - `free_law/partial/train/0000.parquet` (court opinions)
  - `nih_exporter/pile-train-00000-of-00005.parquet` (grant abstracts)
  - `hacker_news/pile-train-00000-of-00004.parquet` (forum threads)
  - `github/partial/train/0000.parquet` (source code)
- **Pairs**, disjoint and fixed: P1 = free_law + nih_exporter, P2 = hacker_news + github. No earlier experiment used these four sources as separate domains.
- **Passages.** GPT-2 fast tokenizer, Hugging Face `gpt2` revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Tokenize the first 4,000 characters of each document without special tokens. Keep documents with at least 128 tokens. The passage is the first 128 token IDs. In stored order, the first 2,048 kept documents form the held-out **test** set and the next 12,288 form the selection **pool**. No document appears twice. If a file yields fewer than 14,336 kept documents, record that in `results.md` and stop that pair. No substitution.

## Candidates (fixed before download)

- **Clusters.** Within each domain's pool, build a term frequency–inverse document frequency (TF-IDF) matrix over GPT-2 token IDs (scikit-learn `TfidfVectorizer` on space-joined IDs, sublinear term frequency, minimum document frequency 2). Reduce with `TruncatedSVD(64, random_state=19)`, then L2-normalize and run `KMeans(8, n_init=4, random_state=19)`. Order clusters by size, largest first, with ties broken by label.
- **Levels.** For m = 1,…,8, let U_m be the union of the m largest clusters, so U_8 is the whole pool. U_1 has at least 1,536 passages by pigeonhole.
- **Replicates.** Each pair gets r = 0, 1, 2. For each domain d (index 0–3), level m and replicate r, use `numpy.random.default_rng(190000 + 1000·d + 100·r + m)` to permute U_m. The first 1,024 passages form draw **A** (training). The next 512 form draw **B** (independent check), disjoint from A.
- **Candidate (P, m, r).** The training set is the A draws of both domains: 2,048 passages and 262,144 tokens, exactly 50% per domain. **Random selection** is level m = 8, a uniform sample from the full pool.

## Scores (computed on each candidate's draw A; gate also on draw B)

- **Task2Vec diversity (T2V).** Use the repository's `diversity.task2vec.Task2Vec` with the pretrained GPT-2 probe above in float32 and train mode. Use a frozen probe with zero adaptation epochs; [Experiment 17](../17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/results.md) found frozen versus adapted rank correlation 0.973 on 11 corpora. Run one autoregressive Monte Carlo Fisher pass with `legacy_shift_mc_targets=False`, ignore index 50256, microbatches of 8 and torch seed `191000 + batch index`. Restore the pretrained weights before every batch. Split draw A into 8 batches of 256 (128 per domain). Use `default_rng(192000 + 100·pair + 10·r + m)` to shuffle each domain's 1,024 rows, then take consecutive blocks. Draw B gives 4 batches of 256. Distance is the cosine distance between x/(x+y+1e-8) and y/(x+y+1e-8) over all 134,993 filters in float64. **T2V = mean of all pairwise distances** (28 for A, 6 for B).
- **Lexical baselines.** **L1** is the Shannon entropy in bits of the candidate's pooled unigram token distribution. **L2** is the number of distinct adjacent token pairs divided by all within-passage transitions. Both use draw A. Higher is "more diverse" for every score.
- **Selection rule.** For each unit (P, r), each method picks the level with the highest score among m = 1,…,8, lowest m on ties.

## Training and evaluation (identical for every candidate)

- GPT-2 architecture trained from scratch: 6 layers, width 384, 6 heads, context 128, GPT-2 vocabulary, dropout 0.1. AdamW with betas (0.9, 0.95), weight decay 0.1 on matrices only, peak learning rate 6e-4, 40 linear warmup steps, then cosine decay to 10%. Use batches of 32 passages, bfloat16 autocast, gradient clipping at 1.0 and **400 steps** (1,638,400 tokens, 6.25 epochs). Torch seed and data-order seed are `193000 + 100·pair + 10·r + m`. No early stopping, tuning or checkpoint selection.
- **Primary outcome: held-out cross-entropy (CE).** For each domain, take the mean next-token loss in nats over all 127 predictions of every test passage. Then average the two domains of the pair with equal weight.
- **Secondary, descriptive.** CE on the first 2,048 non-overlapping 129-token windows of the C4 English validation file already used in [Experiment 14](../14_same_support_div_sweep_fixed_budget_13Dec2026/PROTOCOL.md).
- In total that is 2 pairs × 3 replicates × 8 levels = **48 training runs** and 2 × 3 × 8 × 12 = **576 Task2Vec embeddings**.

## Hypotheses, tests and decisions

The independent unit is (pair, replicate): n = 6. Replicates within a pair share the test set and clusters, which weakens independence. That limitation is stated in advance.

- **Gate G (reproducible separation; a prerequisite, not in the family).** For each unit, take the Spearman correlation ρ between T2V(A) and T2V(B) across the 8 levels. G passes only if the median ρ ≥ 0.7, ρ ≥ 0.5 in at least 5/6 units and T2V(A) is not constant within any unit. If G fails, H1–H3 are declared **unsupported**, whatever their p-values. They are still computed and reported.
- **H1 (beats random).** Δ_rand = CE(T2V-selected) − CE(m = 8). One-sided exact sign test that P(Δ < 0) > 1/2. A tie, where T2V picks m = 8, counts as a non-win.
- **H2 (beats lexical).** Δ_lex = CE(T2V-selected) − CE(L1-selected). Same test, with ties as non-wins.
- **H3 (validity beyond lexical).** Pool all 48 candidates. Within each unit, z-score T2V and L1 across its 8 levels and center CE. The statistic β is the ordinary least squares coefficient on z(T2V) in CE ~ z(T2V) + z(L1) without intercept. Use a one-sided permutation test that β < 0: permute T2V values across levels within each unit, 10,000 draws with `default_rng(19042)`, p = (1 + #{β_perm ≤ β}) / 10,001.
- **Multiplicity.** Holm step-down over {H1, H2, H3} at familywise α = 0.05. **Support** requires a Holm-adjusted p ≤ 0.05, a negative mean Δ (H1, H2) or negative β (H3), and a passing gate G. Anything else is **not supported**. Exact sign tests with n = 6 have a minimum p of 1/64 = 0.0156, so H1 or H2 can survive only with 6/6 wins.
- **Effect sizes.** Report mean Δ with a 95% percentile bootstrap interval over the 6 units (20,000 draws, `default_rng(19043)`), and β with its permutation p.
- **Descriptive only.** The L2-selected comparison, per-level mean CE, per-unit Spearman correlations of T2V and of L1 with CE, C4 CE, the levels picked by each rule and the agreement between rules.

## Execution rules

Run on free SNAP mercury2 RTX A4000 GPUs only; paid API budget $0.00. Run every cell with no interim tests. Retry technical failures with identical settings. If the time budget interrupts a run, keep every completed cell, report coverage and do not test an incomplete family. Score a unit only when all 8 levels have both CE and T2V. Tear down all GPU processes at exit and confirm with `nvidia-smi`.
