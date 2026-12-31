# Experiment 19 offline replay, 12-31-2026

This supplement records the prospective test of Task2Vec diversity as a training-data selection rule at matched domain exposure, token count and passage length. The [anonymized preregistration](PREREG.md) preserves the frozen decision rules. Its historical claim about prior use of the domains was too broad. Earlier work measured diversity on some individual domains, and these two pairings were new to selection and training. The Experiment 15 erratum is that 0/6 pairs passed its manipulation check.

## Recorded results

The [primary summary](summary.json) and [common-hardware sensitivity summary](summary_sensitivity_h200_m8.json) each cover 48 candidates and six pair–replicate units. Lower cross-entropy is better. The table gives Task2Vec-selected loss minus the comparator's loss, so positive differences favor the comparator.

| Comparison | Primary | Common-hardware sensitivity |
|---|---|---|
| Draw A versus B reproducibility | Median Spearman ρ 0.607, 4/6 units at ρ ≥ 0.5 | Median ρ 0.560, 4/6 units at ρ ≥ 0.5 |
| Versus random selection | 0/6 wins, +0.231 nats [0.109, 0.352], Holm p = 1.000 | 0/6 wins, +0.260 nats [0.140, 0.352], Holm p = 1.000 |
| Versus unigram entropy | 2/6 wins, +0.124 nats [−0.022, 0.270], Holm p = 1.000 | 1/6 wins, +0.152 nats [0.019, 0.283], Holm p = 1.000 |
| Regression controlling for unigram entropy | −0.0145 nats per standard deviation, Holm p = 0.852 | −0.0152 nats per standard deviation, Holm p = 0.830 |

The preregistration requires median ρ ≥ 0.7, at least 5/6 units with ρ ≥ 0.5 and nonconstant draw-A scores within every unit. The gate failed in both summaries. All three hypotheses remain unsupported. The 95% percentile bootstrap intervals resample the six units. Replicates within a pair share test passages and clusters and can share training passages, so the intervals can understate uncertainty.

The six random-selection embedding cells initially used an RTX A4000 and different library versions. The sensitivity analysis replaces their distances using the same H200 setup as the other 42 cells. Both summaries use the same 48 training outcomes. The [receipt inventory](receipts.json) retains the recorded losses, hardware and software versions, seeds, token counts and vector digests. Runtime measurements and training curves are omitted.

## Run from the extracted archive root

Use Python with NumPy and SciPy for replay and pytest for the implementation tests.

```sh
python3 exp19/verify_numbers.py --bundle
python3 -m pytest -q tests/test_exp19_selection.py
```

The verifier computes the within-draw diversity scores from each saved 12×12 distance matrix, then replays the rankings, gate, effect estimates, bootstrap intervals, permutation test and Holm correction with [the analysis code](analyze.py). It checks both summaries against the training receipts and checks coverage of the primary and sensitivity embedding receipts.

The replay starts from saved distances, lexical scores and losses. The archive does not contain raw vectors, tokenized passage caches, model weights or training code. Recomputing distances from the vectors, lexical scores from tokens or losses from a model requires those original inputs. Vector digests are recorded provenance. They cannot be checked against vector contents without the vectors.
