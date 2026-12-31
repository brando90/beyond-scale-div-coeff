# Matched token order and domain separation — 12-30-2026

**Doc link:** <https://github.com/brando90/beyond-scale-div-coeff/tree/main/experiments/18_matched_token_order_and_domain_separation_start_30Dec2026>

**TLDR:** Experiment 18 tests whether disrupting order alters Task2Vec at fixed unigram counts. See the [locked plan](PREREG.md) and [live results](results.md).

As of 12-30-2026 this folder is a live dependency of the revision packet for *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data*. Keep the path stable for the anonymous supplement builder and manuscript verification.

## Offline replay

Run from the repository root with Python 3.11 or later, NumPy, SciPy, pytest and Matplotlib. The verifier checks the vector digests and recomputes all recorded distances via the cosine formula. It independently checks the contrast indexing, confidence intervals, sign tests and Holm correction. The smaller anonymous archive omits the vectors and starts at the distance matrices.

```bash
E=experiments/18_matched_token_order_and_domain_separation_start_30Dec2026
python3 "$E/verify_numbers.py"
python3 -m pytest -q tests/test_exp18_order.py
python3 "$E/analyze.py"
python3 "$E/plot.py"
```

Each of the ten compressed arrays in `vectors/` contains 16 vectors. A key such as `b20_S5` means biomedical batch zero, shuffled order, five epochs. The prefix indexes patents 0–19 then biomedical batches 20–39. For each quartet, rows and columns of `distances.json` are the two patent batches followed by the two biomedical batches in original order, then the same four shuffled. Only distances across distinct batches enter the contrasts. `quartets.csv` contains all four settings by ten quartets. `receipts.json` records software versions, seeds, timings, data and vector hashes, and aggregate diagnostics. The loss field is the final training minibatch only.

## Recollecting on authorized hardware

The run used the seed-42 JSON caches from Experiment 17 and a local snapshot of the pinned GPT-2 revision. Source passages are excluded. If rebuilding the caches with the [Experiment 11 script](../11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/smoke_and_cache_batches.py), specify `--corpora uspto pubmed --seed 42 --num_batches 20 --batch_size 512 --max_len 128`. Upstream streams can change. The collector requires exact input hashes from [the plan](PREREG.md). The cache parent must contain `cached_batches/{uspto,pubmed}.json` and `hf_cache/hub/`.

Use a fresh output directory and a compatible PyTorch and Transformers environment. Choose empty device IDs after checking availability. On interruption, rerun against the same directory only after the original workers exit. Receipts with matching vector hashes are reused.

```bash
export PYTHON=/path/to/environment/bin/python
bash "$E/launch.sh" "$CACHE_PARENT" "$CELLS" 0 1
mkdir -p "$REPLAY"
python3 "$E/analyze.py" --cells "$CELLS" --dest "$REPLAY"
```

The runtime wrapper accepts any positive number of empty devices up to 40. One worker per device owns a disjoint subset of batches. Collection uses no model server. Bitwise equality of GPU arithmetic across machines or software versions is not assumed.
