"""Experiment 18. Harvest complete paired vectors once or replay the small distance tables."""
import argparse
import csv
from collections import Counter
import io
import json
from math import comb
from pathlib import Path

import numpy as np

from collect import digest, INPUT, REV

HERE = Path(__file__).resolve().parent
PRIMARY = [('blocks', 'order'), ('full', 'order'), ('blocks', 'attenuation'), ('blocks', 'gap_S')]
ORDERS = ('N', 'S')


def batch_ids(k):
    return (2*k, 2*k+1, 20+2*k, 21+2*k)


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def harvest(root, dest):
    """Validate all rows first. Retain aggregates and checksums, never source text or row hashes."""
    data = {'batches': [], 'cells': []}
    hashes = []
    vectors = {}
    for j in range(40):
        folder = root / f'b{j:02d}'
        b = read(folder / 'batch.json')
        assert b['corpus'] == tuple(INPUT)[j//20] and b['batch'] == j % 20
        assert b['input_sha256'] == INPUT[b['corpus']] and b['j'] == j
        h = b.pop('row_hashes')
        assert len(h) == b['rows'] == 512 and b['histograms_checked'] == 1536
        hashes.append(h)
        data['batches'].append(b)
        for ep in [5, 0]:
            for order in ORDERS:
                name = f'{order}{ep}'
                r = read(folder / (name + '.json'))
                v = np.load(folder / (name + '.npy'), allow_pickle=False)
                assert v.shape == (134993,) and v.dtype == np.float32
                assert r['vector'] == digest(v) and r['input'] == b[order]
                assert (r['order'], r['epochs'], r['j'], r['seed']) == (order, ep, j, 181000+j)
                assert r['revision'] == REV and np.isfinite(v).all() and v.min() >= 0
                data['cells'].append(r)
                vectors[j, ep, order] = v
    freq = Counter(x for row in hashes for x in row)
    quartets = [set(x for j in batch_ids(k) for x in hashes[j]) for k in range(10)]
    shared = Counter(x for q in quartets for x in q)
    data['duplicates'] = dict(unique=len(freq), extra=20480-len(freq),
                              unique_in_multiple_quartets=sum(n > 1 for n in shared.values()),
                              rows_in_multiple_quartets=sum(freq[x] for x, n in shared.items() if n > 1))
    save(dest / 'receipts.json', data)
    folder = dest / 'vectors'
    folder.mkdir(exist_ok=True)
    for k in range(10):
        np.savez_compressed(folder / f'q{k}.npz', **{
            f'b{j:02d}_{o}{ep}': vectors[j, ep, o]
            for j in batch_ids(k) for ep in (5, 0) for o in ORDERS})


def distance(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    den = x + y + 1e-8
    u, v = x/den, y/den
    a, b = np.linalg.norm(u), np.linalg.norm(v)
    if not (a > 0 and b > 0):
        raise ValueError('degenerate vector')
    # Half squared Euclidean distance of the unit vectors equals 1 - cosine.
    d = float(0.5 * np.sum((u/a - v/b)**2))
    if not 0 <= d <= 1 + 1e-12:
        raise ValueError('invalid distance')
    return d


def matrices(dest):
    """Each 8 x 8 matrix is ordered patent i,h then biomedical i,h within N, then S."""
    result = {}
    for k in range(10):
        with np.load(dest / 'vectors' / f'q{k}.npz', allow_pickle=False) as v:
            for ep in (5, 0):
                rows = [v[f'b{j:02d}_{o}{ep}'] for o in ORDERS for j in batch_ids(k)]
                for part, start in [('blocks', 51281), ('full', 0)]:
                    d = np.zeros((8, 8))
                    for a in range(8):
                        for b in range(a):
                            d[a,b] = d[b,a] = distance(rows[a][start:], rows[b][start:])
                    result.setdefault(f'{part}_{ep}', []).append(d.tolist())
    return result


def contrasts(d):
    """No distances between two versions of the same batch enter a contrast."""
    assert d.shape == (8, 8) and np.array_equal(d, d.T)
    assert np.all(np.diag(d) == 0) and d.min() >= 0 and d.max() <= 1 + 1e-12
    out = {}
    for s, corpus in zip((0, 2), INPUT):
        out[corpus+'_N'] = d[s,s+1]
        out[corpus+'_S'] = d[s+4,s+5]
        out[corpus+'_order'] = (d[s,s+5] + d[s+4,s+1] - d[s,s+1] - d[s+4,s+5]) / 2
    out['order'] = (out['uspto_order'] + out['pubmed_order']) / 2
    for t, a in zip(ORDERS, (0, 4)):
        out['within_'+t] = (d[a,a+1] + d[a+2,a+3]) / 2
        out['cross_'+t] = d[a:a+2, a+2:a+4].mean()
        out['gap_'+t] = out['cross_'+t] - out['within_'+t]
    out['attenuation'] = out['gap_N'] - out['gap_S']
    out['within_change'] = out['within_S'] - out['within_N']
    return out


def sign_tail(wins):
    return sum(comb(10, n) for n in range(wins, 11))/1024


def holm(ps):
    idx = np.argsort(ps)
    adjusted = np.empty(len(ps))
    adjusted[idx] = np.minimum(1, np.maximum.accumulate(
        np.asarray(ps)[idx] * np.arange(len(ps), 0, -1)))
    return adjusted.tolist()


def analyze(ds, rec):
    if set(ds) != {'blocks_5', 'full_5', 'blocks_0', 'full_0'} or any(len(x) != 10 for x in ds.values()):
        raise ValueError('expected 10 complete quartets in each setting')
    draws = np.random.default_rng(180042).integers(0, 10, size=(20000, 10))

    def estimate(x):
        x = np.asarray(x)
        assert x.shape == (10,) and np.isfinite(x).all()
        ci = np.percentile(x[draws].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(x.mean()), ci95=ci.tolist())

    rows = []
    estimates = {}
    for key, mats in ds.items():
        vals = [contrasts(np.asarray(d)) for d in mats]
        estimates[key] = {m: estimate([v[m] for v in vals]) for m in vals[0]}
        rows.extend(dict(setting=key, quartet=k, **v) for k, v in enumerate(vals))
    stats = []
    for h, (part, m) in enumerate(PRIMARY, 1):
        key = part + '_5'
        wins = sum(int(r[m] > 0) for r in rows if r['setting'] == key)
        stats.append(dict(id=f'H{h}', setting=key, metric=m, **estimates[key][m],
                          wins=wins, p=sign_tail(wins)))
    for r, adj in zip(stats, holm([r['p'] for r in stats])):
        r['holm'] = adj
        r['supported'] = (adj <= .05 and r['mean'] > 0 and
                          (r['id'] != 'H3' or estimates['blocks_5']['gap_N']['mean'] > 0))
    bs = rec['batches']
    assert [b['j'] for b in bs] == list(range(40))
    diagnostics = {m: sum(b[m] for b in bs) for m in
                   ['rows', 'tokens', 'changed_rows', 'changed_positions', 'histograms_checked']}
    diagnostics.update(rec['duplicates'])
    for o in ORDERS:
        rates = [a/n for a,n in (b['bigrams_'+o] for b in bs)]
        diagnostics['distinct2_'+o] = estimate([np.mean([rates[j] for j in batch_ids(k)])
                                                 for k in range(10)])
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return dict(primary=stats, diagnostics=diagnostics, estimates=estimates), f.getvalue()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cells', type=Path, help='complete collection directory, omit for offline replay')
    ap.add_argument('--dest', type=Path, default=HERE)
    args = ap.parse_args()
    if args.cells:
        harvest(args.cells, args.dest)
        save(args.dest / 'distances.json', matrices(args.dest))
    summary, table = analyze(read(args.dest / 'distances.json'), read(args.dest / 'receipts.json'))
    save(args.dest / 'summary.json', summary)
    (args.dest / 'quartets.csv').write_text(table)
    print(json.dumps(summary['primary'], indent=2))
