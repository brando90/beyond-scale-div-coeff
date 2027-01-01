# Experiment 20 results — Task2Vec draw stability and selection regret, 01-01-2027

As of 01-01-2027. Averaging two Task2Vec draws improved selection against draw A on the archived court-opinions and NIH grant abstracts pair. On the Hacker News and GitHub pair, both draws and their average repeatedly picked the same poorly performing level. These are retrospective results for the 48 Experiment 19 candidates (six pair–replicate units, eight levels per unit).

[Preregistered analysis](PREREG.md) · [Full unit, agreement and decomposition tables](measurements.md) · [Original Experiment 19 results](../19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/results.md)

## Scientific outcomes

Uniform sampling at coverage level 8 achieved the lowest observed cross-entropy in all six units. Regret relative to the eight-candidate hindsight minimum therefore equals excess loss versus uniform sampling in this archive. The hindsight comparison is diagnostic. Each rule won against uniform in 0/6 units in each hardware summary.

| Embedding summary | Pair or scope | Units | A excess | B excess | Equal average excess | Average − A |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primary | Court opinions + NIH grant abstracts | 3 | +0.111 | +0.119 | +0.000 | −0.111 |
| Primary | Hacker News + GitHub | 3 | +0.352 | +0.352 | +0.352 | +0.000 |
| Primary | Pooled | 6 | +0.231 | +0.235 | +0.176 | −0.056 |
| All-H200 sensitivity | Court opinions + NIH grant abstracts | 3 | +0.167 | +0.018 | +0.018 | −0.150 |
| All-H200 sensitivity | Hacker News + GitHub | 3 | +0.352 | +0.352 | +0.352 | +0.000 |
| All-H200 sensitivity | Pooled | 6 | +0.260 | +0.185 | +0.185 | −0.075 |

Values are mean cross-entropy differences in nats, rounded independently. A negative change favors the rule named first.

- **Court opinions + NIH grant abstracts.** A and B picked different levels in 3/3 replicates on both summaries. Even the replicate with Spearman rank correlation of 0.881 in the primary summary and 0.810 on H200 switched between levels 8 and 7. In the primary summary the average selected uniform in 3/3 units. Its improvement over A came from a single switch from level 3 to level 8, which saved 0.333 nats in that unit and 0.056 nats when averaged over all six. With common embedding hardware, the average matched B in 3/3 units and switched from A in all three. The switch-group mean change was −0.150 nats, contributing −0.075 nats to the six-unit mean. The unchanged choices contributed zero to the change in both summaries.
- **Hacker News + GitHub.** A, B and their average all chose level 2 in 3/3 units on both summaries, costing 0.318–0.386 nats per unit relative to uniform and averaging +0.352 nats. In replicate 0, A/B Spearman correlation was 0.905 in the primary summary and 0.929 on H200, yet the chosen level incurred +0.386 nats of regret. This poor choice survived high rank agreement. The other two replicates also retained level 2 despite lower rank agreement.
- **Pooled agreement and change.** A and B agreed on the top choice in 3/6 units for each summary. A and the average agreed in 5/6 primary units and 3/6 H200 units. B and the average agreed in 4/6 and 6/6, respectively. All three agreed in 3/6 under each setup, all on Hacker News + GitHub. Against B, averaging improved mean loss by 0.059 nats on the mixed-hardware summary, with two switches, and made exactly the same six choices on H200. The unchanged units still averaged +0.211 nats versus uniform for average versus A in the primary summary, and +0.352 nats on H200.

The pair rows show leave-one-pair-out sensitivity. For example, the average's excess loss spans 0.000–0.352 nats in the primary summary and 0.018–0.352 on H200 when retaining one pair at a time. Population intervals and p-values are unavailable for this design. The three replicates of a pair share sources, clusters and test sets and can share training passages. Draw B is disjoint from A within a candidate, uses fewer batches, and selects from outcomes of models trained on A. Each cell has one recorded training seed, and only two pairs are represented. The two hardware summaries reuse the same 48 training outcomes. The observed rank and choice changes therefore cannot identify a causal share of regret due to ranking noise or establish generalization to other domains.

## Gate and scope

Experiment 19's reproducibility gate remains failed. Median A/B Spearman correlations were 0.607 and 0.560, against a required 0.7, with 4/6 units at or above 0.5 against a required 5/6 in each summary. The original hypotheses on uniform selection, unigram entropy and incremental prediction all remain unsupported. The original technical failures and retries remain part of the Experiment 19 record. This replay retains all 48 final aggregate outcomes and provides no new eligibility decision.

## Offline reproduction and implementation checks

The replay reads two aggregate summary blobs directly from the pinned source revision in local Git. It validates the full grid, reconstructs both archived scores from their corresponding within-draw distance blocks, verifies that both hardware summaries share the same recorded losses and cross-checks the original draw-A selections, uniform comparison and recorded gate. Source passages, per-token evaluation data, embeddings and model weights are unnecessary for this replay. It cannot verify the archived distances from raw embeddings or the recorded losses from model predictions.

From the repository root with Python 3.10 or later:

```sh
python3 -B experiments/20_task2vec_draw_stability_and_selection_regret_start_01Jan2027/replay.py --check
python3 -B -m unittest discover -s experiments/20_task2vec_draw_stability_and_selection_regret_start_01Jan2027 -v
```

The first command checks both summaries and matches the committed tables byte for byte. Omit `--check` to print the regenerated tables. The second command runs 17 synthetic implementation tests. Those tests cover selection, ties, regret, decomposition, rank agreement and archive input validation.
