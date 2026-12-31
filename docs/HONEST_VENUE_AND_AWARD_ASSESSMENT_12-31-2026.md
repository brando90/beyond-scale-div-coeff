# Beyond Scale — Submission assessment, 12-31-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-31-2026.md>

**TLDR:** As of 12-31-2026, I would still return the scoped revision of *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* to Transactions on Machine Learning Research (TMLR) #10746. I would not submit it to the International Conference on Machine Learning (ICML) 2027. Award NO. The prospective selection study that the 12-30-2026 assessment named as the #1 blocker has now run, and it came out negative.

| Decision | Readiness | Evidence behind the judgment |
|---|---:|---|
| TMLR #10746 revision | 7/10 | A reproducible, probe-dependent variability measure with baselines, disjoint batches, uncertainty, counterexamples, an order intervention and now a preregistered negative selection result. The paper's claims match its evidence. |
| ICML 2027 | 2/10 | The main route to a broader contribution, using the coefficient to choose data, failed prospectively on fresh domain pairings. What remains is a careful measurement study of one metric family. |
| Best paper | 1/10 | No general learning result and no useful selection rule. |

These scores express my assessment of the research. They are not acceptance probabilities, and they do not verify the live OpenReview status.

## What changed

[Experiment 19](../experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/results.md) was preregistered at [`270656b`](https://github.com/brando90/beyond-scale-div-coeff/commit/270656b7949da770d7fd990273b04eabb68447bf) before any data. It drew 48 candidate training sets from two Pile domain pairings that no earlier experiment trained on. Every candidate had identical token budget, domain split and passage length, and topic coverage varied with the number of clusters drawn. A six-layer GPT-2 was trained on each.

- **Reproducibility gate failed.** The coefficient's ranking of eight candidates had median Spearman ρ = 0.607 between two disjoint draws, below the preregistered 0.7.
- **Never better than random selection.** The highest-diversity candidate lost by +0.231 nats [+0.109, +0.352], with 0/6 wins (2 ties), Holm p = 1.000.
- **Not better than unigram entropy.** It lost by +0.124 nats [−0.022, +0.270], with 2/6 wins, Holm p = 1.000. The within-unit slope beyond entropy was −0.0145 nats per standard deviation, Holm p = 0.852.
- **Robust to a hardware confound.** The six random-selection embeddings first ran on a different GPU and library version. Recomputing them on common hardware left every verdict unchanged (H1 0/6, +0.260 nats; gate median 0.560).
- **Direction flips by domain pair.** The coefficient rose with coverage on court opinions + grant abstracts. On forum threads + code it peaked at two clusters, costing 0.32–0.39 nats.

## What still limits the paper

- **Scale.** The study used 262,144 training-token positions per candidate, a 6-layer model, frozen probes and two pairs. It does not rule out a benefit at scale. Test passages come from the same source files as the pool, which plausibly favors broad coverage.
- **Incremental validity over lexical statistics.** Here unigram entropy tracked held-out loss at least as well as Task2Vec. The [Experiment 18](../experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/results.md) order sensitivity is also shared by a bigram statistic.
- **Human validation.** The four reference scores in [the annotation script](../experiments/06_gpt4_annotation_validation/run_gpt4_annotation.py) are constants without a verified batch configuration. No human study exists.
- **Anonymous supplement.** The archive in Experiment 11 predates Experiment 19 and needs a rebuild before posting.

## #1 blocker for the next wave

[p 7/10] Test incremental validity over unigram entropy. Preregister a known-composition benchmark on fresh domains: mixtures of k = 1, 2, 4 and 8 sources at matched token counts. Require Task2Vec to rank k on held-out draws better than unigram entropy, distinct bigrams and a sentence-embedding Vendi score, using a paired bootstrap on Kendall τ. If Task2Vec does not beat unigram entropy, the paper should present it as one of several comparable variability measures.
