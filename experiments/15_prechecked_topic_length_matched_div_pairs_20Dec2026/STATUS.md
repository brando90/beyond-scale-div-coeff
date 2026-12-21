# Exp 15 STATUS

- 2026-12-20 ~23:40 CT: PRE-REGISTERED. PROTOCOL.md, scripts, pairs_meta.json and design QA (Claude clauded-su, Codex codexd-vals) committed to main BEFORE any Exp 15 Task2Vec value or training run exists.
- Candidate pairs: 6 disjoint topic- and length-matched folds (24 arm .bin files, 12 screening + 12 confirmation Task2Vec window caches) staged on SNAP mercury2 at /dfs/scratch0/brando9/bsdc_exp15_20Dec2026/cand; sha256 verified against the Mac staging copies.
- Next: sched_exp15.sh runs Task2Vec screening then confirmation, evaluates gate.py, and waits for TRAIN_OK. Gate numbers will be committed to main before TRAIN_OK is created.
- Task2Vec screening: not started at commit time. Training: not started.
