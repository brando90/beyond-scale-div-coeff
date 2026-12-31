# Experiment 18 — Token order and domain separation at fixed unigram counts, 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/results.md> · [Companion Google Doc](https://docs.google.com/document/d/1xkrHND0Jw6Dhm1UG9X6zZlqwuYYkiQKDUgd9i9EI898/edit)

**Status:** Complete. Measurements ran from 18:30 to 18:43 CST on 12-30-2026.

**Last updated:** 12-30-2026 18:58 CST

After five epochs of adaptation, GPT-2 distinguished original from shuffled batches in all ten groups. For blocks alone, the average within-source distance fell from 0.01800 to 0.01467 (change −0.00333, 95% interval [−0.00413, −0.00266]). With all filters it barely changed (−0.00002 [−0.00082, +0.00064]). The blocks-only patent–biomedical gap fell from 0.03167 to 0.02180. All four prespecified contrasts were positive in 10/10 groups each (Holm-adjusted p = 0.00390625 each).

| Phase | Status | Count |
|---|---|---:|
| Source checksums | DONE | 2/2 |
| Matched probe vectors | DONE | 160/160 |
| Preregistered tests | DONE | 4/4 supported |

## What the four tests measure

We used the 20 original batches of 512 passages per source from Experiment 17’s eleven-corpus run. The earlier cross-domain comparison used the first ten batches per source by design ([sampling code](../17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026/run_exp17_gpu.py#L525-L557)). That run did not record cache hashes, so we cannot verify historical byte identity. Treat these samples as overlapping. We recomputed both orders with fresh paired seeds. For each passage we shuffled the interior tokens once, keeping both endpoints, padding and batch assignment fixed. Each group (quartet) contains two consecutive patent batches and two consecutive biomedical batches. All 40 batches appear in exactly one quartet.

The **order contrast** compares two different batches from the same source. We average the two original–shuffled distances and subtract the average of the original–original and shuffled–shuffled distances, then average the result across sources. No passage is compared directly with its shuffled copy. This contrast measures whether the two orders are distinguishable. The change in the diversity coefficient instead compares shuffled–shuffled against original–original distances.

The **domain gap** subtracts the mean of two within-source distances from the mean of four cross-source distances. The **drop** is the original gap minus the shuffled gap. Token counts are matched between each passage and its own shuffled version. Patent and biomedical vocabularies still differ.

| Test | Five-epoch GPT-2 contrast | Mean [95% interval] | Positive | Raw p | Holm p | Decision |
|---|---|---:|---:|---:|---:|---|
| H1 | Order contrast, blocks only | 0.049338 [0.048779, 0.049937] | 10/10 | 0.00097656 | 0.00390625 | Supported |
| H2 | Order contrast, all filters | 0.035841 [0.035459, 0.036227] | 10/10 | 0.00097656 | 0.00390625 | Supported |
| H3 | Drop in blocks-only gap | 0.009865 [0.009637, 0.010119] | 10/10 | 0.00097656 | 0.00390625 | Supported |
| H4 | Remaining blocks-only gap | 0.021805 [0.021315, 0.022369] | 10/10 | 0.00097656 | 0.00390625 | Supported |

The [plan](https://github.com/brando90/beyond-scale-div-coeff/commit/76254fbc456ad917f503ed1ded71529fcff1796b) predates all permutations and measurements. All four tests use the exact one-sided binomial tail for the number of positive quartets under a null probability at most one half. Ties count as non-wins. Holm correction controls the familywise error rate at 0.05 under valid marginal tests. Decisions also require a positive mean, plus positive original separation for the drop. A sign test addresses consistency across groups. Intervals describe **means**, using 20,000 common bootstrap samples of ten whole quartets with replacement (seed 180042). They are marginal, conditional on these sources, truncation, one permutation per passage and one probe seed per batch.

![Order contrasts and paired gaps in ten groups of four batches](matched_order.png)

## All settings

Distances are dimensionless. “Within” uses the ten prespecified batch pairs per source, averaged across sources. These estimates need not equal an all-pairs coefficient. The zero-epoch rows and all untested contrasts are descriptive.

| Filters / epochs | Order contrast | Original gap | Shuffled gap | Drop | Original within | Shuffled within | Within change |
|---|---|---|---|---|---|---|---|
| blocks / 5 | 0.049338 [0.048779, 0.049937] | 0.031670 [0.031167, 0.032189] | 0.021805 [0.021315, 0.022369] | 0.009865 [0.009637, 0.010119] | 0.018000 [0.017366, 0.018771] | 0.014674 [0.014431, 0.014952] | -0.003326 [-0.004129, -0.002656] |
| full / 5 | 0.035841 [0.035459, 0.036227] | 0.067935 [0.066843, 0.069090] | 0.059386 [0.058267, 0.060565] | 0.008548 [0.007988, 0.009014] | 0.223090 [0.222386, 0.223954] | 0.223070 [0.222530, 0.223534] | -0.000020 [-0.000818, 0.000636] |
| blocks / 0 | 0.044681 [0.044331, 0.044933] | 0.030683 [0.030006, 0.031480] | 0.023723 [0.023355, 0.024187] | 0.006959 [0.006532, 0.007407] | 0.017566 [0.016799, 0.018507] | 0.014483 [0.014071, 0.015078] | -0.003082 [-0.004153, -0.002205] |
| full / 0 | 0.040424 [0.039766, 0.041056] | 0.067661 [0.066419, 0.068992] | 0.052088 [0.051041, 0.053320] | 0.015573 [0.014855, 0.016351] | 0.258218 [0.257135, 0.259462] | 0.281281 [0.280323, 0.282141] | 0.023063 [0.022090, 0.023916] |

## Intervention checks and limitations

- All 61,440 full-passage, input-prefix and target histogram comparisons passed. Each original passage had a unique truncated input. The permutation changed 20,480/20,480 rows and 2,483,823/2,576,580 attended positions. Shared source structure can still weaken independence.
- A cheap order-sensitive baseline also responds. The mean fraction of distinct within-passage bigrams per batch went from 0.585169 [0.583573, 0.586890] to 0.818038 [0.817208, 0.818877]. Unigram entropy and token support are unchanged by construction. No test ranks the metrics against each other.
- Permuting token IDs changes local co-occurrences, subword combinations, positional patterns and predictability together. The experiment cannot identify semantic diversity, the effect of natural paraphrases, or the benefit of selecting training data. The sources and original passages were known before the plan was frozen.
- No language model was pretrained for this control. We adapted the tied GPT-2 head for five epochs or left all weights frozen. Both used train-mode dropout, one aligned categorical Monte Carlo draw per position, and the same new seed within a matched pair. Frozen weights do not imply deterministic features.

The full within-source change was +0.02306 [0.02209, 0.02392] for the frozen probe. Its difference from the five-epoch pattern cautions against treating similar rankings on natural corpora as evidence that adaptation is immaterial to an intervention. This comparison is descriptive.

## Reproduction and run record

[Protocol](PREREG.md) · [Collector](https://github.com/brando90/beyond-scale-div-coeff/blob/0ff3786/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/collect.py) · [Replay instructions](README.md) · [Receipts](receipts.json) · [Raw vectors](vectors/) · [Distances](distances.json) · [Quartet rows](quartets.csv) · [All estimates](summary.json) · [Verifier](verify_numbers.py)

PyTorch 2.10.0+cu128, Transformers 4.57.6, NumPy 2.2.6. Eight free RTX A4000 cards ran the matched cells in parallel, with 1.70 summed device-hours inside the measurement loop and 3862 MiB maximum allocated per worker. New paid API spend $0.00. No protocol changes.

## Revision and verification

[Revised packet commit](https://github.com/brando90/beyond-scale-div-coeff/commit/36b9b862aeb0a43860bc5006255e417da67e3122) · [TMLR §3.14 and Table 5](../../paper_latex/TMLR_2026_BeyondScale/main.pdf) · [DMLR mirror](../../paper_latex/DMLR_2026_BeyondScale/00_dmlr_beyond_scale.pdf) · [Technical report](../../paper_latex/mega_tech_report/mega_tech_report.pdf) · [Response draft](../11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/openreview_revision_response.md) · [Anonymous supplement](../11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/tmlr_10746_anonymous_supplementary.zip)

[Light QA](qa/light_qa_12-30-2026.md) used Stanford Claude Opus 5.5, 1 model, 1 stage. The builder addressed four findings and reran the checks. All 16 tests passed in both the repository and a fresh archive extraction. The [revision verifier](qa/verify_revision.py) checked the numbers in all three PDFs. No upload to OpenReview was made.

The eight GPU workers exited and released their devices. The initial estimate for the wave was 60 ± 20 minutes. Collection, review and verification took about 34 minutes from the 18:24 CST start. No queued jobs remain.

**TLDR-end:** [beyond-scale-div-coeff: Wave 3] All four tests met their criteria. The order effect does not establish that selecting higher-scoring text improves training.
