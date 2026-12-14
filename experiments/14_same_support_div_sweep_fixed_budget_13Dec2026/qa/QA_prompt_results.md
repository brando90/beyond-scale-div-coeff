Hey, Brando here. Hard, adversarial mega-QA of my Exp 14 amendment-A1 results (beyond-scale-div-coeff, TMLR #10746). Be blunt. Check:
1. Is AMBIGUOUS (manipulation check failed) the correct application of the pre-registered A1 rule below? Could it be argued NOT SUPPORTED or SUPPORTED?
2. Any error in the numbers or the analysis script (pasted)? Anything anti-conservative or mislabeled?
3. Is the exploratory section (div vs C4 CE across 4 arms, rho=-1) honestly framed? Is the 1/24 statement right?
4. What claim can I honestly make in the paper now? One best next experiment that is runnable overnight on 2 A4000s.
Format: numbered answers 1-4, each <= 5 lines, then "OVERALL: AGREE / DISAGREE with AMBIGUOUS" + top 3 fixes to results.md. Under 450 words. Do not edit any files.

===== Pre-registered A1 rule (amendment_A1.md, committed before any run) =====

## Amendment A1 (13–14 Dec 2026, ~00:15 PT): committed BEFORE any Exp 14 training run or Task2Vec value existed
**Why.** Mega-QA (agy: Gemini 4 Carbon High + Claude Opus 5.5 High, independently; reviews in `qa/`) agreed the
original P1 cannot identify a diversity effect. In a p-only sweep, div is a fixed concave function of p, so β just
measures the curvature of CE in p, and ordinary data-mixing laws already predict convex CE(p) with no diversity mechanism.
The VIF > 10 guard can't catch this (corr(div, p) ≈ 0 by symmetry). Both reviewers also flagged a degenerate 5-arm
bootstrap (~10% singular resamples) and a mismatch: Task2Vec pools were mixed by document count, training by token fraction.
No run had started (no free GPU), so the design is amended; the old sweep scheduler was stopped with zero jobs launched.

**New primary design: fixed composition, manipulated diversity.** All primary arms train at p = 0.5 (token windows half
USPTO, half PubMed), 50M training tokens, the same model and optimizer as above, on a matched number of *unique* tokens:
7.5M per domain (15M total, ≈3.3 epochs).
- **LOW_d**: in each domain, docs from randomly drawn k-means clusters (k = 16; sublinear TF-IDF over GPT-2 token ids →
  TruncatedSVD-100 → MiniBatchKMeans, seed 0), starting with 2 clusters and adding random clusters until ≥ 7.5M tokens.
  Draws d ∈ {0, 1} use disjoint clusters.
- **HIGH_d**: in each domain, random docs from all clusters, truncated to 7.5M tokens.
- 2 draws × 2 seeds × {LOW, HIGH} = 8 runs. Code: `prep_subsets.py`, `train_eval.py --tag/--uspto_bin/--pubmed_bin`.
- **Task2Vec (manipulation check)**: the unmodified Exp 11 A2 pipeline on 10,240 decoded 512-token windows sampled from each
  arm's own training stream (fixes the doc-vs-token mismatch).
  **Manipulation passes iff div(HIGH_d) − div(LOW_d) ≥ 0.012 for both d** (0.012 = the PubMed−USPTO gap from Exp 13).

**New decision rule** (Δ_ds = CE_C4(LOW_d, s) − CE_C4(HIGH_d, s); 4 pairs; t_3 95% CI):
- **SUPPORTED** (more diversity → lower held-out CE at fixed domain composition and unique-token budget): the manipulation
  passes, mean Δ > 0, 4/4 pairs > 0, the t_3 CI excludes 0, and mean Δ on WikiText-103 is > 0.
- **NOT SUPPORTED**: the manipulation passes and either the t_3 CI upper bound < +0.02 nats (equivalence: no practically
  relevant benefit) or mean Δ < 0 with a CI excluding 0.
- **AMBIGUOUS**: the manipulation fails, or anything else.

**Secondary (descriptive only; no diversity inference):** sweep p ∈ {0, .25, .5, .75, 1} × 2 seeds (p = .10/.90 dropped),
which replicates the Exp 13 mixture advantage at small scale (P3), plus token-window Task2Vec per sweep arm.
The original P1/P2 regression is demoted to descriptive and reported with its known non-identifiability.
**Known caveats:** one domain pair; LOW vs HIGH also differ in which topics they cover (two disjoint random cluster draws
partly address this); a small model / 50M tokens; n = 4 pairs.
Outputs: `outputs_A1/` (mercury2 `/lfs/mercury2/0/brando9/bsdc_exp14_13Dec2026/outputs_A1`). Scheduler: `sched_A1.sh`
(fully free GPUs only).

===== results.md =====
# Exp 14 (amendment A1) results: fixed composition, manipulated diversity (14 Dec 2026)

**Pre-registered verdict (A1 rule, a2e9682): AMBIGUOUS — the manipulation check failed.**
H1 ("more Task2Vec diversity → lower held-out CE at fixed domain composition and unique-token budget") is neither
supported nor refuted by the primary test. The k-means "LOW-diversity" subsets did not reliably have lower Task2Vec
diversity than the random "HIGH" subsets, so the LOW-vs-HIGH contrast does not test diversity as measured.

Runs: 8/8 primary (LOW/HIGH × 2 draws × 2 seeds), 4/4 primary Task2Vec, 10/10 secondary sweep runs, 1/5 sweep Task2Vec
(p=0.50 done; p=0, .25, .75, 1 not run as of 08:10 PT — see Status). The primary verdict does not depend on the sweep.
All runs: GPT-2 6L/512d (44.9M params), 1,525 steps, 49.97M training tokens, p=0.5 (realized 0.500–0.501).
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
Mean Δ **−0.0698**, SD 0.2746, t_3 95% CI **[−0.507, +0.367]**, 2/4 pairs > 0.
WikiText-103: mean Δ **+0.0059**, CI [−0.343, +0.355], 2/4 > 0.
In-domain (reported only): PubMed val Δ +0.406 [0.348, 0.463], USPTO val Δ +0.201 [0.139, 0.262], 4/4 > 0 each
(LOW subsets cover fewer topics, so they generalize worse in-domain, as expected).

Seed noise is small (same-arm seed differences ≤ 0.053 nats on C4); the Δ sign is set by the draw, not the seed.

## Exploratory (NOT pre-registered; post hoc, n = 4 arms, do not cite as a test)
Across the 4 subset arms, seed-averaged C4 CE falls monotonically with measured div:
LOW1 0.1638 → 6.870; HIGH0 0.1724 → 6.765; HIGH1 0.1734 → 6.704; LOW0 0.1917 → 6.460.
Spearman ρ = −1.0 (C4 and WikiText); Pearson r(div, C4 CE) = −0.994. With 4 points, ρ = −1 happens by chance with
probability 1/24 ≈ 0.042 under a random ordering, and the arms differ in topic content, not only diversity. This is a
hypothesis for a new pre-registered test, not evidence for H1.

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
control Task2Vec diversity (draw 0 raised it), which is itself a finding about what Task2Vec measures.

## What this means for the paper
No change from Exp 13: the defensible claim is that the two-domain mixture beats either single domain at fixed scale
(now replicated at small scale, −0.105 nats on C4), with the diversity link correlational. A future test should
manipulate diversity by selecting subsets on measured Task2Vec diversity (pre-registered), with more draws.

===== analyze_A1.py =====
"""Exp 14 amendment A1 analysis: implements exactly the A1 decision rule in PROTOCOL.md (committed a2e9682 before any run).
Primary: Delta_ds = CE_C4(LOW_d, s) - CE_C4(HIGH_d, s), d in {0,1}, s in {0,1}; mean, t_3 95% CI.
Manipulation check: div(HIGH_d) - div(LOW_d) >= 0.012 for both d (token-window Task2Vec, Exp 11 A2 pipeline).
Secondary (descriptive): WikiText-103 Delta; sweep P3 (mix50 - best single) and per-arm CE/div."""
import json, glob, sys
from pathlib import Path
import numpy as np
from scipy import stats

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs_A1")
def load(n): return json.load(open(OUT / f"{n}.json"))
def ce(r, ev): return r["eval"][ev]["ce"]
def t2v(n):
    f = OUT / "t2v" / f"{n}_seed42.json"
    if not f.exists(): return None
    d = json.load(open(f)); return d["task2vec"]["mean"] if "task2vec" in d else d
res = {"design": "A1", "pairs": [], "div": {}}
for k in ["high0", "low0", "high1", "low1"]: res["div"][k] = t2v(k)
gaps = {d: (res["div"][f"high{d}"] - res["div"][f"low{d}"]) if None not in (res["div"][f"high{d}"], res["div"][f"low{d}"]) else None for d in (0, 1)}
res["div_gap_high_minus_low"] = gaps
manip = all(g is not None and g >= 0.012 for g in gaps.values())
res["manipulation_passes"] = manip
def deltas(ev):
    out = []
    for d in (0, 1):
        for s in (0, 1):
            lo, hi = load(f"low{d}_s{s}"), load(f"high{d}_s{s}")
            out.append({"d": d, "s": s, "ce_low": ce(lo, ev), "ce_high": ce(hi, ev), "delta": ce(lo, ev) - ce(hi, ev)})
    x = np.array([o["delta"] for o in out]); m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x)); t = stats.t.ppf(0.975, len(x) - 1)
    return {"pairs": out, "mean": m, "sd": x.std(ddof=1), "t3_ci": [m - t * se, m + t * se], "n_pos": int((x > 0).sum()), "n": len(x)}
P = deltas("c4_val"); W = deltas("wikitext103_val")
res["primary_c4"] = P; res["secondary_wikitext"] = W
for ev in ["pubmed_val", "uspto_val"]:
    try: res[f"descr_{ev}"] = deltas(ev)
    except KeyError: pass
lo, hi = P["t3_ci"]
if manip and P["mean"] > 0 and P["n_pos"] == 4 and lo > 0 and W["mean"] > 0: dec = "SUPPORTED"
elif manip and (hi < 0.02 or (P["mean"] < 0 and hi < 0)): dec = "NOT SUPPORTED"
else: dec = "AMBIGUOUS" + ("" if manip else " (manipulation check failed)")
res["decision"] = dec
# secondary sweep (descriptive)
sw = {}
for f in sorted(glob.glob(str(OUT / "p[0-9][0-9][0-9]_s*.json"))):
    r = json.load(open(f)); sw.setdefault(r["p_pubmed"], {})[r["seed"]] = {k: v["ce"] for k, v in r["eval"].items()}
res["sweep"] = {str(p): v for p, v in sorted(sw.items())}
res["sweep_div"] = {p: t2v(f"sweep_p{p}") for p in ["000", "025", "050", "075", "100"]}
if all(p in sw for p in (0.0, 0.5, 1.0)):
    m = {p: np.mean([sw[p][s]["c4_val"] for s in sw[p]]) for p in (0.0, 0.5, 1.0)}
    best = 0.0 if m[0.0] < m[1.0] else 1.0
    res["P3_c4_mix50_minus_best_single"] = {"mean": m[0.5] - m[best], "best_single_p": best,
        "seed_paired": [sw[0.5][s]["c4_val"] - sw[best][s]["c4_val"] for s in sw[0.5] if s in sw[best]]}
json.dump(res, open(OUT / "exp14_A1_results.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float))
