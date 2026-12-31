# Wave 4 checkpoint — Experiment 19, 12-31-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/blob/main/experiments/19_prospective_task2vec_selection_fresh_domain_pairs_start_31Dec2026/CKPT_exp19_wave4.md>

Created: 12-31-2026 01:58 CST
Last updated: 12-31-2026 02:17 CST

## Goal
This runs the #1 blocker from the 12-30-2026 verdict, a prospective test of whether selecting training data by Task2Vec diversity beats random selection and a lexical baseline on fresh domain pairs.

## What ran
Owner: Claude Code (stanford-claude / clauded-su, Opus 5.5). The plan was preregistered at `270656b` before any data. 48/48 candidates, 576/576 embeddings and 48/48 training runs completed. Results are at `6db820b`. The manuscripts, technical report and README were updated afterwards.

## Results
The gate failed (median ρ 0.607). H1 0/6, +0.231 nats [+0.109, +0.352]. H2 2/6, +0.124 [−0.022, +0.270]. H3 Holm p 0.852. All three not supported. With all embeddings on one GPU type the verdicts are unchanged. See [results.md](results.md).

## Stuck / blocked
Nothing is running. Both GPUs used (skampere2 GPU 5, mercury1 GPU 6) were released, and `nvidia-smi` showed no Experiment 19 process. The other user's process on skampere2 GPU 5 was left untouched. The anonymous supplementary archive (`experiments/11_.../build_anonymous_supplement.py`) does not yet include Experiment 19.

## Next steps
1. [p 7/10] Rebuild the anonymous supplement with an anonymized `exp19/` folder (PREREG without links, summary, analysis, verify script and test), then rerun its leak check.
2. [p 7/10] Run the known-composition incremental-validity benchmark named in the [12-31-2026 assessment](../../docs/HONEST_VENUE_AND_AWARD_ASSESSMENT_12-31-2026.md).
3. Raw vectors (~300 MB) remain at `/lfs/skampere2/0/brando9/bsdc_exp19_31Dec2026/out/t2v/` for any re-analysis. Replay with `python3 verify_numbers.py`.

## Brando to-do
Post the revised TMLR #10746 packet on OpenReview. Only an author can do this.

## Log
12-31-2026 01:33 CST -- Preregistration pushed (`270656b`) before any download.
12-31-2026 01:35 CST -- Data prep done: 4 domains × 14,336 passages, hashes in prep_meta.json.
12-31-2026 01:37 CST -- mercury2 was fully occupied by other jobs, so work moved to skampere2 GPU 5 and mercury1 GPU 6.
12-31-2026 01:45 CST -- Workers running. The mercury1 environment was switched after a GPT-2 import failure.
12-31-2026 01:51 CST -- Training shard 3 ran out of memory in evaluation and was retried with identical settings on the H200.
12-31-2026 01:56 CST -- 48/48 cells done. Analysis and replay run on the cluster and the laptop.
12-31-2026 01:59 CST -- Results pushed (`6db820b`).
12-31-2026 02:03 CST -- TMLR (49 pp), DMLR (63 pp) and technical report (9 results) rebuilt with 0 overfull boxes and 0 undefined references. Pushed `3b2e16f`.
12-31-2026 02:10 CST -- Light QA (personal Codex, 1 model, 1 stage): PASS_WITH_FIXES, 0 critical, 4 major, 6 minor.
12-31-2026 02:12 CST -- Recomputed the six m = 8 embeddings on the H200 (QA major 3). Sensitivity analysis leaves every verdict unchanged. My processes released skampere2 GPU 5.
12-31-2026 02:16 CST -- All 10 findings resolved ([QA record](qa/light_qa_12-31-2026.md)). 22/22 tests passed. PDFs rebuilt (TMLR 49 pp, DMLR 64 pp) with 0 overfull boxes and 0 undefined references.
