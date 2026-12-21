# Mega-QA: verify the Exp 15 pre-training gate verdict (beyond-scale-div-coeff)

You are an independent reviewer. Read-only: do NOT modify, commit, push, or delete any file, and do not contact anyone.
Work only inside the current directory, which contains:
- PROTOCOL.md: the pre-registration (committed before any Exp 15 Task2Vec value existed; git commit 177fce5)
- gate.py, analyze_exp15.py, sched_exp15.sh, pairs_meta.json
- outputs/gate.json, outputs/gate.txt, outputs/exp15_results.json, outputs/analysis.txt, outputs/sched.log
- outputs/screen/*.json (Task2Vec screening, window seed 7, probe seed 42) and outputs/confirm/*.json (confirmation, window seed 1007, probe seed 1042), 12 files each (low0..low5, high0..high5)

What happened: the scheduler ran Task2Vec screening and confirmation for all 6 pairs on SNAP mercury2, evaluated the gate, and logged "GATE FAILED: no training. EXP15_DONE". No TRAIN_OK was created and no language model was trained. outputs/exp15_results.json says:
"decision": "AMBIGUOUS (manipulation gate failed: 0 of 6 pairs passed, need >= 4)"

Proposed verdict to verify: **AMBIGUOUS (manipulation gate failed: 0 of 6 pairs passed, need >= 4)**.

Please:
1. Recompute, from the raw per-arm JSONs (task2vec.mean and task2vec.se_jack), every pair's screening gap and confirmation gap div(HIGH_j) - div(LOW_j) and the confirmation 95% CI gap +/- 1.96*sqrt(se_H^2 + se_L^2). Check them against outputs/gate.json. You may rerun gate.py / analyze_exp15.py, writing any output only to /tmp.
2. Check that gate.py implements the pre-registered gate in PROTOCOL.md exactly (thresholds 0.012, CI lower bound > 0, JS <= 0.02, |SMD| <= 0.10, exact 4.8M tokens, >= 4 pairs to train), and that the balance checks in gate.json match pairs_meta.json.
3. Check sched.log for errors, missing runs, or anything showing the gate was evaluated on incomplete or wrong outputs.
4. Decide whether the proposed verdict follows from the pre-registered decision rule. Say whether H1 can be judged at all from Exp 15 (no LM was trained, so there are no C4 or WikiText-103 numbers).
5. Note anything that should be stated honestly in the write-up: e.g. the sign of the gaps (is the LOW/HIGH labeling inverted relative to Task2Vec?), consistency with the Exp 14 inversion, and limits of interpretation.

Return a markdown report with: a first line "VERDICT: AGREE" or "VERDICT: DISAGREE" (with the verdict you think is correct), a table of the 6 pairs with your recomputed screening and confirmation gaps and CIs, any discrepancies found, and a short interpretation. Use only numbers you computed or read from these files.
