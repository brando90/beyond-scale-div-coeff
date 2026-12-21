<!-- Reviewer: Claude (Vals Claude account, clauded-vals). Round-robin pick. -->

VERDICT: AGREE. The correct verdict is **AMBIGUOUS (manipulation gate failed: 0 of 6 pairs passed, need >= 4)**.

## Recomputed gaps
I recomputed every gap from the raw `task2vec.mean` and `task2vec.se_jack` values. The CI is gap ± 1.96·√(se_H² + se_L²). Gap = HIGH − LOW. Every value matches `outputs/gate.json` and `outputs/gate.txt` to the 4 printed decimals. A rerun of `gate.py` into `/tmp` gives the same result: `PASSED [] NO_TRAIN complete`.

| Pair | Screen gap (seed 7/42) | Screen 95% CI | Confirm gap (seed 1007/1042) | Confirm 95% CI | Passes |
|---|---|---|---|---|---|
| 0 | −0.00768 | [−0.00901, −0.00635] | −0.00812 | [−0.00953, −0.00671] | No |
| 1 | −0.01097 | [−0.01236, −0.00958] | −0.00825 | [−0.00994, −0.00657] | No |
| 2 | −0.01001 | [−0.01174, −0.00828] | −0.00878 | [−0.01003, −0.00754] | No |
| 3 | −0.00948 | [−0.01096, −0.00801] | −0.00853 | [−0.01008, −0.00699] | No |
| 4 | −0.00917 | [−0.01132, −0.00702] | −0.00881 | [−0.01128, −0.00635] | No |
| 5 | −0.00887 | [−0.01041, −0.00734] | −0.00895 | [−0.01023, −0.00767] | No |

The screening CI is shown for context only. The protocol applies the CI condition to the confirmation gap.

## Checks of the protocol and files
- **Gate matches the protocol.** `gate.py` implements all six conditions as registered:
  - Screening gap ≥ 0.012.
  - Confirmation gap ≥ 0.012.
  - Confirmation CI lower bound > 0.
  - JS ≤ 0.02.
  - |SMD| ≤ 0.10.
  - Exactly 4,800,000 tokens in both arms and both domains.
  - Training requires ≥ 4 passes and all 6 pairs evaluated.
- **Balance matches `pairs_meta.json`.** JS, SMD and token counts in `gate.json` equal the metadata for all 6 pairs and both domains. The balance checks all pass. JS is at most 0.00020 bits, against the 0.02 limit. |SMD| is at most 0.067, against the 0.10 limit.
- **Failure mode.** Every pair fails the same three conditions: the screening gap, the confirmation gap and the CI lower bound. No pair fails on balance. The gate failed because the manipulation did not work, not because of a technicality.
- **`sched.log` is clean.**
  - There are no FAILED lines, no retries and no missing runs.
  - Exactly 12 screening and 12 confirmation jobs ran, with 12 DONE lines in each phase.
  - The order is screen → confirm → "gate evaluated" → "GATE FAILED: no training. EXP15_DONE".
  - The scheduler has a guard that stops on missing outputs, and it did not fire. `gate.json` reports `gate_complete: true`.
- **The raw JSONs are consistent.** Each has 20 batches of 512 tokens and 190 batch pairs. The seeds are 42 for screening and 1042 for confirmation, as registered.
- **`exp15_results.json` follows the rule.** It records the decision, 0 passed and `train` false, with no trained pairs. That is correct.

## Discrepancies and caveats
1. **Label hashes differ.** `PROTOCOL.md` pins `labels_uspto.npy` at sha256 30527dd9… and `labels_pubmed.npy` at 9bcbdda9…. `pairs_meta.json` records 7edb6112… (USPTO) and 99522a49… (PubMed). These are probably different hashed objects, such as the array bytes versus the file, but I can't confirm that from these files. Verify it or state it in the write-up.
2. **I did not verify the arm token files.** I did not re-check the 4.8M-token claim from the token files themselves, because they were not provided. I only verified it from the metadata.
3. **The window seeds are not in the JSONs.** I read the seed 7 and seed 1007 window seeds off `PROTOCOL.md` and `sched_exp15.sh`. The JSONs record only the probe seeds, 42 and 1042.

## Interpretation
- **The verdict follows from the rule.** The decision rule says that if fewer than 4 pairs pass, training is skipped and the verdict is AMBIGUOUS. 0 of 6 passed, so the proposed verdict is correct.
- **H1 cannot be judged.** No language model was trained, so there are no C4 or WikiText-103 numbers. H1 is untested. This result is neither support nor refutation.
- **The gaps are all negative.** In every pair, both phases, the "LOW" arm has higher Task2Vec diversity than the "HIGH" arm. The sign flips against the intended direction.
  - Screening gaps run from −0.0077 to −0.0110. Confirmation gaps run from −0.0081 to −0.0090.
  - All 6 confirmation CIs exclude 0 on the negative side.
  - The confirmation gaps are tightly clustered at roughly −0.008 to −0.009.
- **This repeats Exp 14.** The protocol records the Exp 14 result as −0.0193 (draw 0, inverted) and +0.0096 (draw 1, below 0.012). Exp 15 now gives an inverted sign in 6 of 6 pairs, so the Exp 14 inversion was not a one-off.
- **The pattern is systematic and replicated.** The new fresh windows and probe seed reproduce the screening sign and size within about 0.003 per pair. Two probes of the same data agree, so noise is not the explanation.
- **Candidate explanation, not tested.** Documents far from their TF-IDF centroid ("peripheral") evidently have *lower* Task2Vec diversity than documents near it ("typical"). This is a hypothesis. The files do not test it.

## What the write-up should state
- **Say it plainly.** "The manipulation failed, and in the opposite direction from the one registered." Do not describe it as "no effect" or "inconclusive noise."
- **Do not post-hoc relabel the arms.** Swapping the labels so that "HIGH" has higher Task2Vec diversity would give gaps of about +0.008 to +0.011. That is still below 0.012 on confirmation, and it was not pre-registered. Training on the swapped labels would be a new experiment, not a rescue of Exp 15.
- **Limits.** This covers one clustering method (k = 16 TF-IDF/SVD), one probe (GPT-2), one domain pair and one model family. It says nothing about whether diversity affects loss. It says that TF-IDF-centroid typicality is not a controllable proxy for Task2Vec diversity here, and the effect is stable across the two Exp 14 and Exp 15 attempts.
- **Disclosure.** Keep the protocol's pre-registration disclosure (CPU-only construction checks before registration) and the note that no pair was re-selected.

**TLDR-end:** [Exp 15 gate QA: verify the pre-training gate verdict] AGREE. All 6 gaps and CIs reproduce `gate.json` exactly. All 6 gaps are negative (confirmation −0.0081 to −0.0090, CIs excluding 0), so the labels are inverted. `gate.py` and `sched.log` are clean. 0 of 6 pairs passed, no model was trained, and H1 is untested.
