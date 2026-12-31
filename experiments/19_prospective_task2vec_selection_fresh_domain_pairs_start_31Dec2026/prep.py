"""Experiment 19 data step: passages, clusters and A/B draws exactly as in PREREG.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REV = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
DOMAINS = ['free_law', 'nih_exporter', 'hacker_news', 'github']
FILES = {
    'free_law': 'free_law/partial/train/0000.parquet',
    'nih_exporter': 'nih_exporter/pile-train-00000-of-00005.parquet',
    'hacker_news': 'hacker_news/pile-train-00000-of-00004.parquet',
    'github': 'github/partial/train/0000.parquet',
}
N_TEST, N_POOL, L = 2048, 12288, 128


def passages(path, tok):
    kept = []
    for rb in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=['text']):
        texts = [t[:4000] if t else '' for t in rb.column('text').to_pylist()]
        for ids in tok(texts, add_special_tokens=False)['input_ids']:
            if len(ids) >= L:
                kept.append(ids[:L])
                if len(kept) == N_TEST + N_POOL:
                    return np.asarray(kept, dtype=np.int32)
    return np.asarray(kept, dtype=np.int32)


def clusters(pool):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    docs = [' '.join(map(str, row)) for row in pool]
    x = TfidfVectorizer(token_pattern=r'\S+', sublinear_tf=True, min_df=2).fit_transform(docs)
    z = normalize(TruncatedSVD(64, random_state=19).fit_transform(x))
    lab = KMeans(8, n_init=4, random_state=19).fit_predict(z)
    sizes = np.bincount(lab, minlength=8)
    order = sorted(range(8), key=lambda c: (-sizes[c], c))
    return lab, order, sizes


def main(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('gpt2', revision=REV)
    assert tok.is_fast
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for d, name in enumerate(DOMAINS):
        path = a.raw / Path(FILES[name]).name.replace('.parquet', f'_{name}.parquet')
        arr = passages(path, tok)
        if len(arr) < N_TEST + N_POOL:
            meta[name] = dict(error=f'only {len(arr)} kept documents')
            print(name, meta[name], flush=True)
            continue
        test, pool = arr[:N_TEST], arr[N_TEST:]
        lab, order, sizes = clusters(pool)
        draws = {}
        for m in range(1, 9):
            members = np.flatnonzero(np.isin(lab, order[:m]))
            assert len(members) >= 1536
            for r in range(3):
                perm = np.random.default_rng(190000 + 1000 * d + 100 * r + m).permutation(members)
                draws[f'A_m{m}_r{r}'] = np.sort(perm[:1024])
                draws[f'B_m{m}_r{r}'] = np.sort(perm[1024:1536])
                assert not set(draws[f'A_m{m}_r{r}']) & set(draws[f'B_m{m}_r{r}'])
        np.savez(a.out / f'{name}.npz', test=test, pool=pool, labels=lab, order=np.asarray(order), **draws)
        meta[name] = dict(file=FILES[name], sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          cluster_sizes_desc=[int(sizes[c]) for c in order],
                          union_sizes=[int(np.isin(lab, order[:m]).sum()) for m in range(1, 9)],
                          test_sha=hashlib.sha256(test.tobytes()).hexdigest(),
                          pool_sha=hashlib.sha256(pool.tobytes()).hexdigest())
        print(name, meta[name], flush=True)
    (a.out / 'prep_meta.json').write_text(json.dumps(meta, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
