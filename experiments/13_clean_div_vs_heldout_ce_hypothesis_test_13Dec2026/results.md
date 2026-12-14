# Exp 13 results — clean-coefficient re-test of "diversity beyond scale" (13 Dec 2026)

Protocol (pre-registered before any numbers were computed): `PROTOCOL.md`, commit d005d97.
Code: `analysis_exp13.py` (parses `paper_latex/TMLR_2026_BeyondScale/99_appendix.tex` tables
`tab:div_vs_ce_val` / `tab:div_vs_ce_val_cont` directly; CE = ln(ppl), max gap to printed CE 0.0094;
asserts 45 rows / 15 configs). Raw outputs: `outputs/exp13_results.json`, `outputs/A3_per_config_slopes_{c4,owt2}.csv`,
`data/ce_tables_8_9.csv`, `outputs_run.log`. Run on skampere3 (CPU only), cluster bootstrap B=10,000, seed 0.

Clean Task2Vec coefficients (Exp 11 A2, disjoint batches): USPTO 0.1609, PubMed 0.1729, Mix 0.1799.
Legacy coefficients: 0.158 / 0.168 / 0.195.

## Verdict (pre-registered rule): **INCONCLUSIVE**

All CONFIRMED criteria hold **except** `A2 gpt2_8 C4 PubMed−USPTO CI<0`
(−0.0654 [−0.1507, +0.0002]). No REFUTED criterion fires.

## A1 — within-config fixed-effects slope of CE on clean div (nats per unit div; 95% cluster-bootstrap CI)

| subset | C4 | OWT2 |
|---|---|---|
| all15 | −11.95 [−15.02, −9.12] | −15.59 [−21.66, −10.65] |
| gpt2_8 (primary) | −11.10 [−15.44, −7.67] | −16.89 [−27.14, −8.64] |
| llama_7 | −12.92 [−17.49, −8.72] | −14.11 [−18.48, −9.72] |

Legacy coefficients give ~half the slope (all15: C4 −6.08 [−7.38, −4.83]; OWT2 −6.86 [−9.15, −4.82]),
because legacy div spread (0.037) is ~2× the clean spread (0.019). Per +0.01 clean div: −0.11 to −0.17 nats.

## A2 — paired contrasts (mean ΔCE nats, 95% CI, #neg/#pos, exact two-sided sign test)

gpt2_8:

| contrast | C4 | OWT2 |
|---|---|---|
| Mix−USPTO | −0.224 [−0.302, −0.160], 8/0, p=0.0078 | −0.317 [−0.502, −0.165], 8/0, p=0.0078 |
| Mix−PubMed | −0.159 [−0.197, −0.121], 8/0, p=0.0078 | −0.092 [−0.164, −0.020], 6/2, p=0.29 |
| Mix−best single | −0.151 [−0.183, −0.118], 8/0, p=0.0078 | −0.092 [−0.164, −0.020], 6/2, p=0.29 |
| PubMed−USPTO | −0.065 [−0.151, +0.0002], 5/3, p=0.73 **(fails)** | −0.225 [−0.439, −0.075], 8/0, p=0.0078 |

all15: C4 Mix−best −0.129 [−0.169, −0.094], 15/0, p=1e-4; C4 PubMed−USPTO −0.100 [−0.162, −0.044], 11/4, p=0.12.
OWT2 Mix−best −0.077 [−0.137, −0.021], 10/5, p=0.30; OWT2 PubMed−USPTO −0.211 [−0.332, −0.112], 14/1, p=0.001.
llama_7 OWT2 Mix−best −0.061 [−0.159, +0.020], 4/3.

## A3 — scale interaction
Spearman(per-config slope, log params), C4 all15: −0.37 [−0.78, 0.15]; vs log tokens: 0.20 [−0.38, 0.71].
All CIs include 0: no evidence the effect shrinks (or grows) with scale in this range.

## A4 — ranks
15/15 configs have a negative per-config slope on both C4 and OWT2; perfect rank order (ρ=−1)
in 11/15 (C4) and 9/15 (OWT2).

## A5 — Exp 08 per-document C4 NLL (20k docs, paired document bootstrap)
Released HF checkpoints (not the paper tables). gpt2-204M mix and gpt2-810M-2.2B mix HF artifacts are
excluded: their `wte` weights are byte-identical to the USPTO checkpoints (upload error).
Mix beats both components in all 5 valid GPT-2 families (e.g. 117M-2.2B Mix−PubMed −0.177 [−0.182, −0.172]).
PubMed−USPTO on C4 is **positive** (PubMed worse) in 3 families: 117M +0.036 [0.030, 0.043];
51M-1.31B +0.057 [0.050, 0.063]; 51M-557M +0.061 [0.054, 0.068]; ≈0 at 345M (+0.0008 [−0.005, 0.007]);
negative at 1.5B-180M (−0.289) and 204M (−0.121).

## Interpretation
The mixture advantage is large and robust (15/15 configs on C4). But the only diversity contrast that does
not also add a second domain (PubMed vs USPTO, Δdiv=0.012) is inconsistent on C4, and with three diversity
levels from one domain pair the data cannot separate "higher Task2Vec diversity" from "training covers two
domains". The defensible claim today: *at fixed scale, the more diverse two-domain mixture gives lower
held-out CE than either single domain, consistent with — but not proof of — a diversity effect.*

## Caveats
3 diversity levels, one domain pair; single seed per GPT-2 config; A5 uses HF artifacts (two corrupt mix
uploads excluded); the paper tables are the only source for A1–A4.

## Resolution
Exp 14 (same-support USPTO/PubMed proportion sweep at a fixed token budget, multiple seeds), which varies
div while holding domain support fixed.

## Addendum (14 Dec 2026, ~00:30 PT): mega-QA robustness, not part of the pre-registered rule
Reviewers: agy Gemini 4 Carbon (High) and Claude Opus 5.5 (High), run independently. Reviews are in
`experiments/14_.../qa/`. Both agree INCONCLUSIVE is the correct application of the rule.
**t_{G−1} 95% CIs for A2** (`tci_exp13.py` → `outputs/A2_t_intervals.json`). Percentile bootstraps over G = 7–8 clusters
under-cover, so the t intervals are the more conservative reading:

| subset / eval | Mix−best single | PubMed−USPTO |
|---|---|---|
| gpt2_8 C4 | −0.151 [−0.192, −0.109] ✔ | −0.065 [−0.165, +0.034] ✘ |
| gpt2_8 OWT2 | −0.092 [−0.186, +0.002] ✘ | −0.225 [−0.470, +0.020] ✘ |
| llama_7 C4 | −0.104 [−0.194, −0.014] ✔ | −0.139 [−0.254, −0.024] ✔ |
| llama_7 OWT2 | −0.061 [−0.184, +0.062] ✘ | −0.196 [−0.341, −0.050] ✔ |
| all15 C4 | −0.129 [−0.171, −0.086] ✔ | −0.100 [−0.168, −0.032] ✔ |
| all15 OWT2 | −0.077 [−0.143, −0.012] ✔ | −0.211 [−0.340, −0.083] ✔ |

Under t intervals, two more gpt2_8 OWT2 gates miss, so the verdict stays **INCONCLUSIVE** (not closer to CONFIRMED).
all15 pools dependent runs (the GPT-2 51M configs share data; the LLaMA runs share an architecture), so all15 is optimistic.

**Further QA points recorded:**
1. The A1 FE slope is essentially a rescaled Mix−USPTO contrast (3 fixed div values), so A1/A4 add little beyond A2.
   The effective number of datasets is 3.
2. The div values carry no error bars (Task2Vec jackknife SE ≈ 0.0006).
3. A5 document-bootstrap CIs exclude training-seed variance.
4. PubMed−USPTO flips sign between C4 and OWT2, which fits *eval proximity* as well as diversity.

**Honest claim for the paper today:** "At matched scale, the USPTO+PubMed mixture beats the better single domain on C4 in
15/15 configs (−0.129 nats, t-CI [−0.171, −0.086]); it is also the most diverse of the three datasets, but with one
domain pair this cannot be attributed to diversity." Drop "nats per unit div" as an effect size.
Exp 14 (amendment A1) tests diversity at a fixed domain composition.
