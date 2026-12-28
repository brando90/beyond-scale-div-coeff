# Honest Venue & Award Readiness Assessment — Beyond Scale (`12-28-2026`)

- **Paper:** *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data*
- **Current Submission:** TMLR submission `#10746` (OpenReview [`3ndFgcqAic`](https://openreview.net/forum?id=3ndFgcqAic)), revised `main.pdf` (`45` pp, double-blind, `0` LaTeX errors / `0` undefined refs / `0` overfull boxes / `0` anonymity leaks) + `DMLR` mirror `00_dmlr_beyond_scale.pdf` (`59` pp) + rebuilt anonymized supplementary archive `tmlr_10746_anonymous_supplementary.zip` (`119` entries, `0` leaks, covering Exps `11`–`16`).
- **As of:** `12-28-2026` (post-Experiments `11`–`16` and post-dual-family independent QA fixes, `$0.00` new paid API spend).

---

## Executive Verdict (Direct Answer to Brando's Honesty Prompt — Reconciled With Dual-Family SAC QA)

> *"Honestly, what is the state of this project? Do you think it's ready to be submitted (given the results, knowing the manuscript might need more work) to ICML 2027 (or its true target venue)? Or to be an award paper? Be as honest as possible."*

Both independent adversarial Senior Area Chair (SAC) reviewers — **`agy` (`gemini-4-carbon-high`)** and opposite-family **`codex` (`gpt-6.3-astra xhigh`, `personal-codex`)** — initially placed the pre-fix draft on `HOLD` (catching exact `wte`-vs-XOR attribution, `Appendices C.2 & M` reconciliation, `legacy_shift_mc_targets` documentation, stale supplementary zip, and Exp 14 WikiText-103 table errors in the mega report). All verified critical, major, and minor issues have now been fixed and deterministically re-verified (`8/8` pytest, `0` LaTeX errors/overfull/leaks, rebuilt anonymous supplement). The **post-fix dual-family SAC consensus** is:

| Venue / Bar | `agy` (`gemini-4-carbon-high`) | `codex` (`gpt-6.3-astra xhigh`) | Consensus Bottom Line (Post-QA Fixes) |
|---|---|---|---|
| **TMLR `#10746` (TRUE target venue — already under review!)** | **`7.0–7.5 / 10`** (`Solid Accept`) | **`7.0–7.5 / 10`** (`Plausible Accept` post-fix; `5.5/10` pre-fix) | **YES — READY TO UPLOAD REVISION (Standard Certification, not Featured).** Every experimental ask from `Scgf`, `816e`, and `4H4L` is empirically answered with valid U-statistic inference, modern baselines, batch-grouping controls, GINC falsification, cross-probe correlations, SHA-256 checkpoint forensics, AND the `Exp 16` layer-wise anatomy (`wte = 94.9%–96.7%`, disjoint XOR `70.6%–76.0%`) transparently reconciled across `Sec. 3.13`, `Sec. 5`, and `Apps. C.2 & M`. |
| **ICML 2027 Main Track** | **`3.0–4.0 / 10`** (`Clear Reject`) | **`4.0 / 10`** (`Reject`) | **NO — DO NOT RETARGET TO ICML 2027.** Active at TMLR `#10746`, already rejected at ICLR 2024 & 2025, sub-convergent small-scale training (`51M–1.5B` GPT-2 at `180M–2.2B` tokens; `6.36M–25.4M`-token LLaMA-2 7B) over one specialized domain pair (`USPTO`/`PubMed`), null downstream benchmark correlations (`p > 0.18`), unresolved causality (`Exps 13–15`), and `Exp 16` shows `94.9%–96.7%` of `1,511 s` GPT-2 Task2Vec sits in `wte` (`~1,145×` the runtime of `1.3 s` `Distinct-n`) without a demonstrated large-scale causal win beyond lexical breadth. |
| **TMLR / ICML Best-Paper or Outstanding Award** | **`1.0 / 10`** (`No`) | **`1.5 / 10`** (`No`) | **NO.** Not an award paper: causality between diversity and generalization remains unisolated (`Exps 13–15`), incremental predictive utility of full Task2Vec over cheap lexical support remains untested, and the paper's real value is **rigorous, self-critical measurement science and honest scoping** — an archival TMLR contribution, not a conference award contender. |

---

## Why TMLR `#10746` Is Well-Positioned Today (Subjective Assessment Grounded in TMLR Criteria)

TMLR's acceptance criterion asks whether **"the claims are well-supported by accurate, convincing, and clear evidence, and some individuals in TMLR's audience would be interested"** — not SOTA or trillion-token scale. On that criterion, after our post-QA fixes:

1. **Every reviewer objection (`Scgf`, `816e`, `4H4L`) is answered with reproducible artifacts:**
   - Valid degree-2 U-statistic leave-one-batch-out jackknife ($t_{N-1}$) & unbiased batch bootstrap CIs (`Exp 11 A1/A2`), with legacy Table 1 pair-level margins withdrawn and `sample_disjoint_batches()` fixed (`8/8` pytest passing).
   - Matched disjoint-batch baselines across `11` classic & modern corpora (`USPTO`, `PubMed`, `Mix`, `WikiText-103`, `FineWeb-Edu`, `C4`, `The Pile`, `Dolma`, `OpenWebText`, `FineWeb`, `SlimPajama-6B`) comparing Task2Vec against SBERT/BGE/GPT-2 Vendi & RKE, `Distinct-1..4`, and LDA, with 4-stage RTX A4000 compute timings (`1,511.0 s` vs `1.3 s–38.4 s`) and 3-seed variance decomposition (`Exp 11 A2`).
   - Fixed-corpus batch-grouping control (`0.1811` uniform -> `0.2435` semantic-clustered on identical `10,240` docs, `Exp 11 A3`), GINC duplication falsification (`0.0283–0.0291`) + variety/disparity/balance sweeps (`Exp 11 A4`), cross-probe correlations (`GPT-2`/`Pythia-160M`/`Qwen2.5-0.5B`, pairwise $r \ge 0.862$, `Exp 11 A5`), balanced MMLU domain slices (`5/5` authentic triplets Mix lowest macro-CE & medical CE) + SHA-256 checkpoint forensics exposing `2` duplicate HF mix checkpoints (`Exp 11 A6`, `Table 7`), and `29/29` verified literature additions (`Exp 12`).
2. **Exps 13–16 turn two failed causal manipulations into a concrete mechanistic finding (`Section 3.13`, `Figure 9`, `Appendices C.2 & M`):**
   - Exact additive decomposition across `51` GPT-2 Fisher analyses (`48` unique `.npy` files, `max_identity_err = 9.16e-16`) proves `transformer.wte` supplies **`94.9%–96.7%`** of full GPT-2 Task2Vec (`70.6%–76.0%` strictly disjoint `wte` XOR, `18.3%–23.7%` shared active `wte`, `1.5%–1.8%` below-threshold), whereas all 12 Transformer blocks contribute only **`3.3%–5.1%`**.
   - Explains why `Exp 15` inverted `6/6` pairs (`-0.0081` to `-0.0090`): full-pool SVD-100 centroid distance negatively correlates with within-length TTR ($\text{partial } r = -0.241 / -0.178$; `285/320` & `292/320` strata), placing `+556.8` more batch-pair input-token XOR into `LOW`, with all `wte` driving `98.2%–111.4%` (`81.0%–91.2%` disjoint XOR alone) of the negative confirmation gap while additive blocks move positively in `5/6` folds (`+0.000532`, $t_5=+2.81, p=0.038$; `BLOCKS_ONLY` `+0.000528`, $t_5=+2.28, p=0.072$).
   - Shows that excluding `wte`/`wpe` (`BLOCKS_ONLY`, `83,712` filters) drops uniform random noise `UB` strictly below all 11 real corpora (`0.00747` vs `0.00894–0.01404`) while clarifying that full Task2Vec's uniform-mixture gain over USPTO (`+0.01905`) comes from `wte` (`104.0%`: `68.5%` disjoint XOR + `34.5%` shared active `wte`) rather than block-curvature expansion.

---

## Remaining Honest Risks & What Would Change a Conference Verdict

1. **Residual TMLR `#10746` risks:**
   - Reviewers who questioned Task2Vec's `1,511 s` compute cost vs `Distinct-n` (`1.3 s`) and `BGE Vendi` (`38.4 s`) may note that `Exp 16` deflates the original "deep task-structure" framing (we mitigate this directly by never claiming universal superiority, reconciling `Appendices C.2 & M`, and presenting the layer decomposition as an explicit diagnostic contribution).
   - `Section 3.1` (`Figure 2`, `Tables 8–9`) still displays legacy `0.158–0.195` diversity values (cross-referenced to repaired `0.1609–0.1799` in `Section 3.13` and `Section 5`), and `Section 3.6`'s GPT-4o proxy-annotation study retains four hard-coded script constants with unverified batch-config provenance (transparently disclosed).
2. **What would change the conference case for a future follow-up paper (not this TMLR revision):**
   - As `codex` SAC specifically notes, the decisive future experiment is comparing full Task2Vec, `blocks`-only Task2Vec, lexical support, and Epiplexity ($\mathrm{S}_T$, `Exp 12 Track 2`) on held-out corpus mixtures **explicitly matched for both lexical XOR and token-frequency distributions**, testing whether the remaining non-embedding Fisher curvature predicts held-out cross-entropy across independently constructed mixtures.

---

## Actionable Next Steps for Brando (Vacation Triage)

1. **`[p 10/10]` Upload the post-QA TMLR `#10746` revision (`paper_latex/TMLR_2026_BeyondScale/main.pdf` + rebuilt `tmlr_10746_anonymous_supplementary.zip`) and post `openreview_revision_response.md` on OpenReview (`3ndFgcqAic`).**
2. **`[p 7/10]` Review and send `experiments/11_.../email_to_ae_giannis_daras_draft.md` to Action Editor Giannis Daras** after uploading.
3. **`[p 4/10]` Do not run another naive within-topic USPTO/PubMed sweep under `wte`-included Task2Vec.** Any future causal study should control both lexical XOR and shared token-frequency variance (or explicitly isolate `BLOCKS_ONLY` + Epiplexity for a separate follow-up paper).
