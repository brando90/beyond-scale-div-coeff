# Exp 15 STATUS

- 2026-12-20 ~23:40 CT: PRE-REGISTERED. PROTOCOL.md, scripts, pairs_meta.json and design QA (Claude clauded-su, Codex codexd-vals) committed to main BEFORE any Exp 15 Task2Vec value or training run exists.
- Candidate pairs: 6 disjoint topic- and length-matched folds (24 arm .bin files, 12 screening + 12 confirmation Task2Vec window caches) staged on SNAP mercury2 at /dfs/scratch0/brando9/bsdc_exp15_20Dec2026/cand; sha256 verified against the Mac staging copies.
- Next: sched_exp15.sh runs Task2Vec screening then confirmation, evaluates gate.py, and waits for TRAIN_OK. Gate numbers will be committed to main before TRAIN_OK is created.
- Task2Vec screening: not started at commit time. Training: not started.
- 2026-12-20 21:37 PST (23:37 CT): scheduler started on mercury2 (pid 2195416). Screening finished 22:27 PST; confirmation finished 23:16 PST.
- 2026-12-20 23:16 PST (2026-12-21 01:16 CT): **gate evaluated: 0 of 6 pairs passed; GATE FAILED, no training. EXP15_DONE.** No TRAIN_OK created; no LM trained.
- Gate outcome per pair (gap = div(HIGH) − div(LOW)):

| Pair | Screen LOW | Screen HIGH | Screen gap | Confirm LOW | Confirm HIGH | Confirm gap | Confirm 95% CI | Passes |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.175719 | 0.168041 | −0.007678 | 0.175458 | 0.167339 | −0.008120 | [−0.009532, −0.006707] | No |
| 1 | 0.177053 | 0.166083 | −0.010970 | 0.175756 | 0.167504 | −0.008253 | [−0.009940, −0.006565] | No |
| 2 | 0.177445 | 0.167432 | −0.010013 | 0.175874 | 0.167090 | −0.008784 | [−0.010028, −0.007539] | No |
| 3 | 0.176342 | 0.166860 | −0.009482 | 0.175797 | 0.167262 | −0.008535 | [−0.010075, −0.006994] | No |
| 4 | 0.176412 | 0.167242 | −0.009170 | 0.176464 | 0.167652 | −0.008812 | [−0.011278, −0.006347] | No |
| 5 | 0.176202 | 0.167327 | −0.008875 | 0.176685 | 0.167735 | −0.008950 | [−0.010226, −0.007673] | No |

  All pairs passed the topic (JS), length (SMD) and token-count balance checks; all failed the three diversity-gap checks. The LOW arm had higher Task2Vec diversity than the HIGH arm in every pair and both phases.
- 2026-12-21 ~01:45 CT: **DONE. Verdict: AMBIGUOUS (manipulation gate failed: 0 of 6 pairs passed, need >= 4).** H1 untested (no training, no C4 or WikiText-103 numbers). Mega-QA: Claude (Vals) AGREE, Codex (Vals) AGREE. See results.md and qa/.
