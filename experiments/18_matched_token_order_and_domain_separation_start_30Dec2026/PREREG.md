# Experiment 18 preregistration — Matched token order and domain separation, 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026/PREREG.md>

**TLDR:** Can Task2Vec distinguish original from disrupted order with every passage's unigram counts fixed? Does disrupting order attenuate the patent versus biomedical gap? These are distinct claims.

## Freeze and scope

As of 12-30-2026, before any Experiment 18 permutation, probe run, scoring or test, the original passages and Experiment 17 results already exist. The prior cross-domain finding motivated this experiment. No Experiment 18 outcomes exist at freeze. Commit this file before collection and keep it immutable. We test order sensitivity of the measurement, without a claim about semantics, downstream quality, or a unique advantage over n-gram statistics.

**International Conference on Machine Learning (ICML) 2027 form answer — Yes.** The paper includes tests on simulated data, including synthetic grammars and newly randomized token sequences with sampled model targets. Here the original data are reused. No new human subjects, ratings, generated annotations or model judge are involved. This repository records the prospective plan for this experiment only. Leave the optional anonymous public registration URL blank absent an independent anonymous deposit. Do not claim retrospective analyses were preregistered. See the [conference guidance](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/).

## Fixed inputs and intervention

Use Experiment 17's seed-42 cached batches in stored order, 20 batches of 512 rows from each source. SHA-256 of the JSON bytes:

- uspto (patent text, source index 0) `6a74954058d1f152ddb6dbab79c7826fb5be6a8dee24fb5de0311b27ac70a83f`
- pubmed (biomedical abstracts, source index 1) `f5d49f02c477079f1a1eea49a44e9addc51a5ee0e1325f6db0c5af63466e37f0`

No prompt or template. Use the unmodified text field with the fast GPT-2 tokenizer, right truncation and right padding to 128 tokens (end-of-text ID 50256 for padding). In batch b (0–19), set j = 20 × source index + b. Preserve batch membership, row order, attention mask and the first and last attended tokens. For each row in order with length L > 3, permute only indices 1 through L−2 using one NumPy default_rng(180000 + j) per batch. Keep all other rows. Require identical per-row full, input-prefix (excluding last) and target (excluding first) histograms. Record changed rows and positions, duplicate truncated inputs, and the fraction of distinct adjacent token pairs among all within-passage transitions per batch as a cheap descriptive order control. Report failure if any invariant breaks. Do not silently drop rows.

## Probe and randomness

- Hugging Face gpt2, revision 607a30d783dfa663caf39e06633721c8d4cfcd7e, tied weights, float32. Independently initialize each cell from the same pretrained checkpoint. Pair original (N) and shuffled (S) with the same fresh PyTorch seed 181000 + j. This fresh matched design avoids confounding the intervention with historical hardware, seed reuse between domains or library changes.
- Use the repository's Task2Vec at the pre-study revision, in train mode with default dropout, microbatches of 8 in order. Primary adaptation is five epochs of next-token cross-entropy on the tied head (AdamW, learning rate 0.00005, epsilon 1e-8, weight decay 0.0001, default betas). Also run zero adaptation descriptively. One aligned autoregressive Monte Carlo Fisher pass, one categorical draw per position from the full softmax at temperature 1, no generation, filtering or beam search. Use the shifted attention mask and repository ignore index 50256. No historical target shift. Store filterwise means of squared minibatch gradients. Expect 40 batches × 2 orders × 2 settings = 160 vectors. No model selection or tuning.
- For two vectors x,y use cosine distance between x/(x+y+1e-8) and y/(x+y+1e-8), coordinatewise divisions in float64. Use all 134,993 filters (full) or only the last 83,712 (blocks including final layer normalization), renormalizing each partition separately. Distances are in [0,1] up to roundoff. Reject nonfinite or degenerate vectors.

## Estimands, tests and decisions

The unit is a disjoint quartet k = 0,…,9 containing batches i = 2k and h = 2k+1 from **each** source. Keep adjacent batches to avoid outcome-dependent matching. Never count overlapping distances as independent. For each partition and epoch setting compute within each quartet:

1. Within each source, compare **different** batches. The order contrast O is the mean of d(Ni,Sh) and d(Si,Nh) minus the mean of d(Ni,Nh) and d(Si,Sh), averaged across the two sources. It cancels a common within-order dispersion baseline. Also report the original and shuffled within-source distances and their signed difference S minus N. An order contrast is distinct from the change in the diversity coefficient.
2. For each order t, domain gap G(t) is the mean of all four patent–biomedical distances minus the mean of both within-source distances at t. Attenuation A = G(N) − G(S). Report both means and their difference. Interpreting attenuation presupposes positive original separation.

Four one-sided exact sign tests on five-epoch quartet values, all alternatives positive: H1 blocks O, H2 full O, H3 blocks A, H4 blocks G(S). Null for each is probability of a strictly positive contrast at most 1/2 under independent comparable quartet draws. Count zero as a non-win. Compute binomial upper tails with n=10, and Holm step-down adjusted p-values over all four at familywise 0.05. Require adjusted p ≤ 0.05 and positive mean for support. For H3 also require positive mean G(N). State failures as inconclusive. Report wins, means and marginal 95% percentile bootstrap intervals of means (20,000 draws of 10 whole quartets with replacement, NumPy default_rng(180042), same draw indices throughout). These intervals address quartet variation conditional on the two cached sources, one shuffle and one probe seed per batch. They are descriptive, without simultaneous coverage. Duplicates or source dependence may weaken independence. No other tests. All zero-epoch results, per-source breakdowns, bigram control and diagnostics are descriptive.

Collect all cells with no interim testing or optional stopping. Retry technical failures with identical settings. If the time limit interrupts collection, retain every completed cell and report coverage. Do not score an incomplete quartet or test a partial family. If all five-epoch cells finish, analyze the full planned family even if frozen diagnostics are pending. Paid API budget $0.00.
