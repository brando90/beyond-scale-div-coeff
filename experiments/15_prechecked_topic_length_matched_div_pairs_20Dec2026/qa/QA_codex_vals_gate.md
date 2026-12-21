<!-- Reviewer: Codex (Vals Codex account, codexd-vals, model gpt-6.2-astra, reasoning effort high). Round-robin pick. -->

VERDICT: AGREE

**AMBIGUOUS (manipulation gate failed: 0 of 6 pairs passed, need >= 4).** Every HIGH arm had lower measured Task2Vec diversity than its paired LOW arm in both screening and confirmation. All six confirmation intervals lie entirely below zero. The pre-registered rule therefore required stopping before training, leaving H1 untested.

### Independent recomputation

I computed each gap as `task2vec.mean(HIGH) − task2vec.mean(LOW)` and each confirmation interval as `gap ± 1.96 × sqrt(se_jack_HIGH² + se_jack_LOW²)`. Every gap and interval endpoint matched [gate.json](/Users/brandomiranda/bsdc_exp15_qa_review/outputs/gate.json) before rounding.

| Pair | Screening gap | Confirmation gap | Confirmation 95% CI |
|---:|---:|---:|:---|
| 0 | −0.007678 | −0.008120 | [−0.009532, −0.006707] |
| 1 | −0.010970 | −0.008253 | [−0.009940, −0.006565] |
| 2 | −0.010013 | −0.008784 | [−0.010028, −0.007539] |
| 3 | −0.009482 | −0.008535 | [−0.010075, −0.006994] |
| 4 | −0.009170 | −0.008812 | [−0.011278, −0.006347] |
| 5 | −0.008875 | −0.008950 | [−0.010226, −0.007673] |

### Gate and run verification

- **Decision rule.** The code applies the registered inequalities exactly. Both gaps must be ≥ 0.012, and the confirmation CI lower bound must be strictly > 0. Each domain must have JS ≤ 0.02 bits, |SMD| ≤ 0.10, and exactly 4,800,000 tokens in each arm. Training requires all six pairs to be measured and at least four to pass. Every pair failed all three diversity checks and passed all three balance checks. Every balance value and token count in the gate matched the corresponding metadata entry. [Protocol](/Users/brandomiranda/bsdc_exp15_qa_review/PROTOCOL.md) · [Gate code](/Users/brandomiranda/bsdc_exp15_qa_review/gate.py) · [Pair metadata](/Users/brandomiranda/bsdc_exp15_qa_review/pairs_meta.json)
- **Run completeness.** The log records one launch and one `DONE` for each of the 12 arms in each phase, with no recorded Task2Vec failures or retries. All 24 JSONs identify the expected corpus and probe seed (42 or 1042) and report 20 batches of 512. Confirmation finished before gate evaluation. The gate printed `PASSED [] NO_TRAIN complete`, the scheduler logged `GATE FAILED: no training. EXP15_DONE`, and the results contain no trained pairs. [Scheduler log](/Users/brandomiranda/bsdc_exp15_qa_review/outputs/sched.log) · [Gate output](/Users/brandomiranda/bsdc_exp15_qa_review/outputs/gate.txt) · [Analysis result](/Users/brandomiranda/bsdc_exp15_qa_review/outputs/exp15_results.json)

### Provenance discrepancy and interpretation

The protocol lists cluster-label **file** hash prefixes `30527dd9` (USPTO) and `9bcbdda9` (PubMed). The metadata’s `labels_sha256` fields begin `7edb6112` and `99522a49`, respectively. The supplied files do not establish whether the hashes cover the same byte representation, so the differing prefixes leave label provenance unresolved. Window seeds 7 and 1007 are also specified in the protocol but absent from the arm JSONs. The scheduler selects phase-specific caches, so their generation seeds cannot be independently verified here. Neither issue changes the gate arithmetic for the supplied outputs. [Protocol](/Users/brandomiranda/bsdc_exp15_qa_review/PROTOCOL.md) · [Pair metadata](/Users/brandomiranda/bsdc_exp15_qa_review/pairs_meta.json) · [Scheduler](/Users/brandomiranda/bsdc_exp15_qa_review/sched_exp15.sh)

The write-up should retain the registered LOW/HIGH labels. HIGH had greater mean centroid distance in both domains of every pair, yet LOW had greater measured Task2Vec diversity every time. This reproduces the **direction** of Exp 14 draw 0 (−0.0193). Exp 14 draw 1 had a positive, subthreshold gap (+0.0096). The Exp 15 intervals quantify uncertainty in the measured Task2Vec gaps. No language model was trained, so there are no C4 or WikiText-103 cross-entropies from which to judge whether higher diversity improves held-out performance. [Protocol](/Users/brandomiranda/bsdc_exp15_qa_review/PROTOCOL.md) · [Pair metadata](/Users/brandomiranda/bsdc_exp15_qa_review/pairs_meta.json) · [Analysis result](/Users/brandomiranda/bsdc_exp15_qa_review/outputs/exp15_results.json)

**TLDR-end:** [Exp 15: pre-training gate verified] All six pairs reversed the intended Task2Vec contrast. The registered verdict is **AMBIGUOUS**.