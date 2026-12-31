"""One or more matched batches per worker. Raw passages stay in the input cache."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

REV = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
INPUT = {
    'uspto': '6a74954058d1f152ddb6dbab79c7826fb5be6a8dee24fb5de0311b27ac70a83f',
    'pubmed': 'f5d49f02c477079f1a1eea49a44e9addc51a5ee0e1325f6db0c5af63466e37f0',
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def intervene(ids, mask, j):
    rng = np.random.default_rng(180000 + j)
    shuffled = ids.copy()
    lengths = mask.sum(axis=1)
    assert np.array_equal(mask, np.arange(ids.shape[1]) < lengths[:, None])
    for row, n in zip(shuffled, lengths):
        if n > 3:
            row[1:n-1] = rng.permutation(row[1:n-1])
    for x, y, n in zip(ids, shuffled, lengths):
        assert np.array_equal(x[n:], y[n:])
        for section in (slice(n), slice(max(0, n-1)), slice(1, n)):
            assert np.array_equal(np.sort(x[section]), np.sort(y[section]))
    return shuffled


def bigrams(ids, mask):
    pairs = (ids[:, :-1] * 50257 + ids[:, 1:])[mask[:, 1:] == 1]
    return [len(np.unique(pairs)), len(pairs)]


def run(args):
    import torch
    import transformers
    here = Path(__file__).resolve().parent
    root = here.parent if here.name == 'exp18' else here.parents[1]
    sys.path.insert(0, str(root / 'src'))
    from diversity.task2vec import Task2Vec

    assert torch.cuda.device_count() == 1
    cfg = dict(revision=REV, local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained('gpt2', **cfg)
    tok.pad_token = tok.eos_token
    assert tok.is_fast and tok.pad_token_id == 50256
    model = transformers.AutoModelForCausalLM.from_pretrained(
        'gpt2', dtype=torch.float32, **cfg).cuda()
    assert model.transformer.wte.weight is model.lm_head.weight
    info = dict(torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), numpy=np.__version__, revision=REV)
    print(info, flush=True)
    for j in args.indices:
        assert 0 <= j < 40
        name, b = tuple(INPUT)[j // 20], j % 20
        data = (args.cache / f'{name}.json').read_bytes()
        assert hashlib.sha256(data).hexdigest() == INPUT[name]
        texts = json.loads(data)['texts'][512*b:512*(b+1)]
        enc = tok(texts, padding='max_length', max_length=128, truncation=True, return_tensors='np')
        ids, mask = (enc[key].astype(np.int64) for key in ['input_ids', 'attention_mask'])
        assert ids.shape == mask.shape == (512, 128)
        perm = intervene(ids, mask, j)
        out = args.out / f'b{j:02d}'
        out.mkdir(parents=True, exist_ok=True)
        batch = dict(j=j, corpus=name, batch=b, input_sha256=INPUT[name],
                     rows=len(ids), changed_rows=int(np.any(ids != perm, axis=1).sum()),
                     changed_positions=int((ids != perm).sum()), tokens=int(mask.sum()),
                     bigrams_N=bigrams(ids, mask), bigrams_S=bigrams(perm, mask),
                     histograms_checked=3 * len(ids), mask=digest(mask), N=digest(ids), S=digest(perm),
                     row_hashes=[digest(x[:n]) for x, n in zip(ids, mask.sum(axis=1))])
        (out / 'batch.json').write_text(json.dumps(batch))
        for ep in (5, 0):
            for label, x in [('N', ids), ('S', perm)]:
                key = f'{label}{ep}'
                receipt = out / f'{key}.json'
                if receipt.exists():
                    assert digest(np.load(out / f'{key}.npy')) == json.loads(receipt.read_text())['vector']
                    continue
                ds = {'input_ids': torch.from_numpy(x), 'attention_mask': torch.from_numpy(mask)}
                t0 = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                t = Task2Vec(model, classifier_opts={'epochs': ep, 'legacy_shift_mc_targets': False},
                             loader_opts={'batch_size': 8, 'num_workers': 0}, ignore_index=50256)
                torch.manual_seed(181000 + j)
                loss = t._finetune_classifier(ds, t.loader_opts, t.classifier_opts, epochs=ep) if ep else None
                t.compute_fisher(ds)
                v = t.extract_embedding(t.model).hessian.astype(np.float32)
                assert v.shape == (134993,) and np.isfinite(v).all() and v.min() >= 0
                assert np.linalg.norm(v[-83712:]) > 0
                np.save(out / f'{key}.npy', v)
                rec = dict(**info, j=j, seed=181000+j, order=label, epochs=ep, vector=digest(v),
                           input=batch[label], final_minibatch_loss=loss,
                           peak_mib=torch.cuda.max_memory_allocated()/2**20, seconds=time.monotonic()-t0)
                receipt.write_text(json.dumps(rec, allow_nan=False))
                print(f'DONE {j} {key} {rec["seconds"]:.1f}s {rec["peak_mib"]:.0f}MiB', flush=True)
                del t


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('indices', nargs='+', type=int)
    run(parser.parse_args())
