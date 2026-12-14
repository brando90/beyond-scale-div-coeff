# Exp 14 (amendment A1) results: fixed composition, manipulated diversity (14 Dec 2026)

**Pre-registered verdict (A1 rule, a2e9682): AMBIGUOUS — the manipulation check failed.**
H1 ("more Task2Vec diversity → lower held-out CE at fixed domain composition and unique-token budget") is neither
supported nor refuted by the primary test. The k-means "LOW-diversity" subsets did not reliably have lower Task2Vec
diversity than the random "HIGH" subsets, so the LOW-vs-HIGH contrast does not test diversity as measured.

Runs: 8/8 primary (LOW/HIGH × 2 draws × 2 seeds), 4/4 primary Task2Vec, 10/10 secondary sweep runs, 1/5 sweep Task2Vec
(p=0.50 done; p=0, .25, .75, 1 not run as of 08:10 PT — see Status). The primary verdict does not depend on the sweep.
All primary runs: GPT-2 6L/512d (44.9M params), 1,525 steps, 49.97M training tokens, p=0.5 (realized PubMed fraction 0.5007 for seed 0, 0.5024 for seed 1; sweep p=0.5 arm: 0.4999 / 0.5046).
Analysis: `analyze_A1.py` (unchanged rule; ran on the real outputs without field-name changes). Raw: `exp14_A1_results.json`.

## Manipulation check (token-window Task2Vec, unmodified Exp 11 A2 pipeline, seed 42, 20×512)
| arm | div | 95% boot CI |
|---|---|---|
| HIGH0 | 0.1724 | [0.1714, 0.1735] |
| LOW0  | 0.1917 | [0.1869, 0.1996] |
| HIGH1 | 0.1734 | [0.1720, 0.1750] |
| LOW1  | 0.1638 | [0.1626, 0.1650] |

Gap div(HIGH_d) − div(LOW_d): d=0 **−0.0193** (reversed: LOW0 is the most diverse arm), d=1 **+0.0096** (< 0.012 threshold).
Rule needs ≥ 0.012 for both draws → **fails** → AMBIGUOUS regardless of CE.

## Primary CE (C4 val, nats; Δ = CE(LOW) − CE(HIGH))
| d | s | LOW | HIGH | Δ |
|---|---|---|---|---|
| 0 | 0 | 6.4534 | 6.7596 | −0.3063 |
| 0 | 1 | 6.4675 | 6.7710 | −0.3035 |
| 1 | 0 | 6.8434 | 6.7287 | +0.1148 |
| 1 | 1 | 6.8958 | 6.6799 | +0.2159 |
Mean Δ **−0.0698**, SD 0.2746, t_3 95% CI **[−0.507, +0.367]** (nominal: the 4 pairs come from only 2 subset draws, so
the real uncertainty is larger), 2/4 pairs > 0. Draw-level means: d=0 **−0.305**, d=1 **+0.165**; draw-level t_1 95% CI [−3.06, +2.92].
WikiText-103: mean Δ **+0.0059**, CI [−0.343, +0.355], 2/4 > 0.
In-domain (reported only): PubMed val Δ +0.4055 [0.348, 0.462], USPTO val Δ +0.2005 [0.139, 0.262], 4/4 > 0 each
(consistent with LOW subsets covering fewer topics; not tested).

Seed noise is small (same-arm seed differences ≤ 0.053 nats on C4); the Δ sign is set by the draw, not the seed.

## Exploratory (NOT pre-registered; post hoc, n = 4 arms, do not cite as a test)
Across the 4 subset arms, seed-averaged C4 CE falls monotonically with measured div:
LOW1 0.1638 → 6.870; HIGH0 0.1724 → 6.765; HIGH1 0.1734 → 6.704; LOW0 0.1917 → 6.460.
Spearman ρ = −1.0 (C4 and WikiText); Pearson r(div, CE) = −0.994 (C4), −0.939 (WikiText). This pattern was noticed after seeing the data,
the arms differ in topic content and not only diversity, and HIGH0/HIGH1 are within Task2Vec noise of each other. No
significance is claimed. It is a hypothesis for a new pre-registered test, not evidence for H1.
Counterpoint (Gemini QA): LOW0 (15M unique tokens) beats the full-pool p=0.5 sweep arm on C4 (6.460 vs 6.566) while being
0.2–0.4 nats worse in-domain, which suggests LOW0's clusters happen to sit closer to web text; topic proximity to the
eval set may explain the pattern as well as diversity does.

## Secondary sweep (descriptive only; C4 / WikiText CE, mean of 2 seeds)
| p (PubMed) | C4 | WikiText | div |
|---|---|---|---|
| 0.00 | 7.039 | 8.007 | not run |
| 0.25 | 6.674 | 7.673 | not run |
| 0.50 | 6.566 | 7.583 | 0.1729 |
| 0.75 | 6.514 | 7.458 | not run |
| 1.00 | 6.671 | 7.587 | not run |
P3 (mix p=.5 − best single domain, C4): **−0.105** (seed-paired −0.063, −0.147); best single = PubMed. This replicates the
Exp 13 mixture advantage at small scale. The C4 minimum is at p = 0.75, not at balance.

## Caveats
One domain pair; 45M-param model at 50M tokens; C4/WikiText CE is high (6.5–8 nats) because both training domains are far
from web text, so held-out differences reflect out-of-domain transfer at an early stage of training; n = 4 pairs and only
2 cluster draws; LOW vs HIGH also differ in which topics they contain. The cluster-based LOW construction does not
control Task2Vec diversity (draw 0 raised it). The Exp 11 A2 probe truncates each decoded 512-token window to its first
128 GPT-2 tokens, so div here describes window prefixes. Sweep caveat (Codex replay of the sampler): the p=0.5 mixture sees
≈40.9M distinct target positions versus ≈33.9M for either single-domain endpoint, so P3 is not exposure-matched.

## What this means for the paper
No change from Exp 13: the defensible claim is that the two-domain mixture beats either single domain at fixed scale
(replicated here at 44.9M params / 50M tokens: −0.105 nats on C4 vs PubMed-only, 2 seeds; not exposure-matched), with the
diversity link correlational. Next test (QA suggestion): pre-register ~6 fresh topic-matched subset pairs at fixed
composition and unique-token budget, screen them by Task2Vec and confirm the ≥ 0.012 gap BEFORE training, one seed per
draw, analyze at draw level (≈7 GPU-h on 2 A4000s).

## Mega-QA (14 Dec 2026, `qa/`)
Codex (read-only, replayed the script on the archive, reproduced all 72 eval means, checked the rule against a2e9682):
**AGREE with AMBIGUOUS**. Its fixes are applied above (nominal CIs + draw means, exact fractions, 128-token probe,
no chance-probability claim, sweep exposure). It also flagged, for future protocols only: the A1 SUPPORTED and
NOT SUPPORTED branches can overlap (the script checks SUPPORTED first), and "upper bound < +0.02" excludes a meaningful
benefit rather than showing equivalence. Neither affects this verdict. Claude was unavailable (agy third-party quota
exhausted; Claude CLI weekly limit until 11 PM PT). Gemini 4 Carbon High (agy, plan mode): **AGREE with AMBIGUOUS**; its fixes are applied (draw-level t_1 CI, 128-token
probe, no one-sided chance probability, WikiText r, LOW0-vs-sweep proximity counterpoint, rounding).
