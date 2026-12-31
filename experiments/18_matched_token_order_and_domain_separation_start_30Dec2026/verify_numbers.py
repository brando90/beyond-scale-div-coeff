"""Verify Experiment 18 without a GPU. Include vector checks when the repository archive is present."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import HERE, INPUT, REV, analyze, batch_ids, digest, read


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif type(a) == float:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    else:
        assert a == b


def check_vectors(root, rec, ds):
    lookup = {(c['j'], c['order'], c['epochs']): c['vector'] for c in rec['cells']}
    for k in range(10):
        with np.load(root / 'vectors' / f'q{k}.npz', allow_pickle=False) as archive:
            assert len(archive.files) == 16
            for e in (0, 5):
                x = []
                for o in ['N', 'S']:
                    for j in batch_ids(k):
                        v = archive[f'b{j:02d}_{o}{e}']
                        assert v.dtype == np.float32 and v.shape == (134993,)
                        assert digest(v) == lookup[j, o, e]
                        x.append(v.astype(np.float64))
                for a in range(8):
                    for b in range(a):
                        u, v = x[a], x[b]
                        den = u + v + 1e-8
                        for name, first in [('full', 0), ('blocks', 50257+1024)]:
                            s, t = (u/den)[first:], (v/den)[first:]
                            d = 1 - np.sum(s*t) / np.sqrt(np.sum(s*s)*np.sum(t*t))
                            assert abs(d - ds[f'{name}_{e}'][k][a][b]) < 1e-12


def verify(root=HERE):
    ds, rec, summary = [read(root / (key+'.json')) for key in ('distances', 'receipts', 'summary')]
    assert len(rec['cells']) == len({c['vector'] for c in rec['cells']}) == 160
    assert {(c['j'], c['order'], c['epochs']) for c in rec['cells']} == {
        (j,o,e) for j in range(40) for o in 'NS' for e in (0,5)}
    for c in rec['cells']:
        b = rec['batches'][c['j']]
        assert c['revision'] == REV and c['seed'] == 181000+c['j']
        assert c['input'] == b[c['order']] and c['seconds'] > 0
        assert b['input_sha256'] == INPUT[tuple(INPUT)[c['j']//20]]
        assert b['histograms_checked'] == 1536 and b['rows'] == 512
        assert b['bigrams_N'][1] == b['bigrams_S'][1]
        if c['epochs']:
            assert np.isfinite(c['final_minibatch_loss'])
    replay, _ = analyze(ds, rec)
    compare(summary, replay)
    with (root / 'quartets.csv').open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len({(r['setting'], r['quartet']) for r in rows}) == 40
    draws = np.random.default_rng(180042).choice(10, (20000, 10), replace=True)
    for setting, tables in ds.items():
        for k, m in enumerate(tables):
            row = next(r for r in rows if r['setting'] == setting and int(r['quartet']) == k)
            # Independent enumeration by batch labels. Exclude all self comparisons.
            d = np.asarray(m).reshape(2,2,2,2,2,2)
            within, gaps = [], []
            for o in range(2):
                w = np.mean([d[o,s,0,o,s,1] for s in (0,1)])
                within.append(w)
                gaps.append(d[o,0,:,o,1,:].mean() - w)
            mixed = np.mean([d[0,s,i,1,s,1-i] for s in (0,1) for i in (0,1)])
            truth = dict(order=mixed-np.mean(within), gap_N=gaps[0], gap_S=gaps[1],
                         attenuation=gaps[0]-gaps[1], within_change=within[1]-within[0])
            for label, value in truth.items():
                assert abs(float(row[label])-value) < 1e-12
        ordered = sorted((r for r in rows if r['setting'] == setting), key=lambda r: int(r['quartet']))
        for name, estimate in summary['estimates'][setting].items():
            values = np.asarray([float(r[name]) for r in ordered])
            assert abs(estimate['mean'] - values.mean()) < 1e-12
            compare(estimate['ci95'], np.quantile(values[draws].mean(1), [.025,.975]).tolist())
    tests = summary['primary']
    assert [(t['setting'],t['metric']) for t in tests] == [
        ('blocks_5','order'), ('full_5','order'), ('blocks_5','attenuation'), ('blocks_5','gap_S')]
    adj = 0
    for i, t in enumerate(sorted(tests, key=lambda t:t['p'])):
        wins = sum(float(r[t['metric']]) > 0 for r in rows if r['setting'] == t['setting'])
        assert t['wins'] == wins and t['p'] == binom.sf(wins-1, 10, .5)
        adj = min(1, max(adj, (4-i) * t['p']))
        assert t['holm'] == adj
    raw = (root / 'vectors').is_dir()
    if raw:
        check_vectors(root, rec, ds)
    print(f'Verified 160 receipts, 40 quartet rows, four adjusted tests. Raw vector replay: {raw}')


if __name__ == '__main__':
    verify()
