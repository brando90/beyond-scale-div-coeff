# Exp 15 results: Task2Vec-gated, topic- and length-matched within-topic diversity pairs

**Verdict: AMBIGUOUS (manipulation gate failed: 0 of 6 pairs passed, need >= 4).**

Pre-registration: commit `177fce5` (PROTOCOL.md), committed before any Exp 15 Task2Vec value existed.
Run: SNAP mercury2, `/dfs/scratch0/brando9/bsdc_exp15_20Dec2026/`. Scheduler started 2026-12-20 21:37 PST (23:37 CT); gate evaluated 2026-12-20 23:16 PST (2026-12-21 01:16 CT); `sched.log` ends with `GATE FAILED: no training. EXP15_DONE`.
No `TRAIN_OK` was created. **No language model was trained**, so there are no C4 or WikiText-103 numbers, and H1 is untested by Exp 15.

## Pre-training gate (all 6 pairs reported, passed and failed)

Gap = div(HIGH_j) − div(LOW_j), Task2Vec mean over 20 batches × 512. A pair passes only if screening gap >= 0.012, confirmation gap >= 0.012, confirmation 95% CI lower bound > 0, JS <= 0.02 bits, |SMD| <= 0.10 and exactly 4.8M tokens per domain in both arms; training requires >= 4 passing pairs.

| Pair | Screen LOW | Screen HIGH | Screen gap | Confirm LOW | Confirm HIGH | Confirm gap | Confirm 95% CI | JS bits (USPTO / PubMed) | SMD log-len (USPTO / PubMed) | Passes |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.175719 | 0.168041 | −0.007678 | 0.175458 | 0.167339 | −0.008120 | [−0.009532, −0.006707] | 0.000124 / 0.000013 | 0.0600 / 0.0304 | No |
| 1 | 0.177053 | 0.166083 | −0.010970 | 0.175756 | 0.167504 | −0.008253 | [−0.009940, −0.006565] | 0.000142 / 0.000022 | 0.0669 / 0.0362 | No |
| 2 | 0.177445 | 0.167432 | −0.010013 | 0.175874 | 0.167090 | −0.008784 | [−0.010028, −0.007539] | 0.000195 / 0.000021 | 0.0639 / 0.0363 | No |
| 3 | 0.176342 | 0.166860 | −0.009482 | 0.175797 | 0.167262 | −0.008535 | [−0.010075, −0.006994] | 0.000121 / 0.000019 | 0.0627 / 0.0297 | No |
| 4 | 0.176412 | 0.167242 | −0.009170 | 0.176464 | 0.167652 | −0.008812 | [−0.011278, −0.006347] | 0.000061 / 0.000016 | 0.0668 / 0.0361 | No |
| 5 | 0.176202 | 0.167327 | −0.008875 | 0.176685 | 0.167735 | −0.008950 | [−0.010226, −0.007673] | 0.000074 / 0.000020 | 0.0639 / 0.0373 | No |

- Passed pairs: none (0 of 6). `gate.json`: `train: false`, `gate_complete: true`.
- Every pair failed the same three diversity conditions (screening gap, confirmation gap, confirmation CI lower bound > 0). Every pair passed all three balance conditions (topic match, length match, exact token count).
- **The manipulation reversed.** In all 6 pairs and in both phases, the LOW arm (documents nearer their TF-IDF cluster centroid, "typical") has *higher* Task2Vec diversity than the HIGH arm (documents farther from the centroid, "peripheral"). All 6 confirmation CIs lie entirely below zero. Screening gaps range −0.0077 to −0.0110; confirmation gaps range −0.0081 to −0.0090.
- This repeats the direction of the Exp 14 A1 inversion (draw 0: −0.0193; draw 1: +0.0096, below 0.012).

## Checks

- Re-running `gate.py` on the copied per-arm JSONs reproduces `outputs_gate/gate.json` exactly; re-running `analyze_exp15.py` reproduces `outputs_gate/exp15_results.json` exactly.
- `sched.log`: 12 screening + 12 confirmation Task2Vec jobs, all DONE, no FAILED lines or retries.
- Label-hash provenance (raised by both QA reviewers): PROTOCOL.md pins the cluster-label **file** hashes (labels_uspto.npy 30527dd9…, labels_pubmed.npy 9bcbdda9…), and the files on mercury2 match those. `pairs_meta.json` records `labels_sha256` of the label **array bytes** cast to int16 (7edb6112…, 99522a49…). The two are different hashes of the same label files, so there is no provenance mismatch.

## Mega-QA (results gate review, round-robin picked accounts)

- Claude (Vals Claude, `clauded-vals`): **AGREE**. See `qa/QA_claude_vals_gate.md`.
- Codex (Vals Codex, `codexd-vals`, gpt-6.2-astra, high): **AGREE**. See `qa/QA_codex_vals_gate.md`.
- Consensus: the verdict AMBIGUOUS (manipulation gate failed) follows from the pre-registered rule; H1 is untested because no model was trained; the registered LOW/HIGH labels must be kept. Both reviewers note that relabeling the arms after the fact (which would give gaps of about +0.008 to +0.011, still below 0.012 on confirmation) was not pre-registered and would be a new experiment, not a rescue of Exp 15.

## Interpretation and limits

The pre-registered manipulation failed, in the opposite direction from the one intended. Exp 15 therefore gives no evidence for or against H1 (higher Task2Vec diversity gives lower held-out CE at fixed budget, composition, topic and length). What it does show is that, within topic- and length-matched folds of this USPTO/PubMed mixture, TF-IDF-centroid typicality does not control Task2Vec diversity in the intended direction; the reverse ordering is stable across screening and confirmation. Limits: one clustering (k = 16 TF-IDF/SVD), one probe (GPT-2), one domain pair, one construction.

## Files

- `outputs_gate/gate.json`, `outputs_gate/gate.txt`, `outputs_gate/exp15_results.json`, `outputs_gate/analysis.txt`, `outputs_gate/sched.log`
- `outputs_gate/screen/*.json`, `outputs_gate/confirm/*.json` (per-arm Task2Vec outputs; `*_hess.npy` and `*_dist.npy` stay on SNAP)
