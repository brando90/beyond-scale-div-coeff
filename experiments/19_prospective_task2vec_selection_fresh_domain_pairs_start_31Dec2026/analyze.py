"""Experiment 19 preregistered analysis. Usage: analyze.py <out dir with t2v/ and train/> <data dir> <summary.json>."""
import itertools
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

PAIRS = {1: ('free_law', 'nih_exporter'), 2: ('hacker_news', 'github')}
LEVELS = range(1, 9)
TAIL = 134993


def dist(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    s = x + y + 1e-8
    a, b = x / s, y / s
    return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def div(vecs):
    return float(np.mean([dist(x, y) for x, y in itertools.combinations(vecs, 2)]))


def lexical(rows):
    counts = np.bincount(rows.ravel(), minlength=50257).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    l1 = float(-(p * np.log2(p)).sum())
    pairs = rows[:, :-1].astype(np.int64) * 50257 + rows[:, 1:]
    l2 = len(np.unique(pairs)) / pairs.size
    return l1, l2


def sign_p(wins, n):
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def boot(x, seed):
    x = np.asarray(x)
    idx = np.random.default_rng(seed).integers(0, len(x), (20000, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def beta(ce, zt, zl):
    X = np.stack([zt, zl], 1)
    return float(np.linalg.lstsq(X, ce, rcond=None)[0][0])


def z(v):
    v = np.asarray(v, dtype=np.float64)
    sd = v.std()
    # A constant score fails the gate; give it zero weight instead of dividing by zero.
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def main(out, data, dest):
    zs = {n: np.load(data / f'{n}.npz') for p in PAIRS.values() for n in p}
    rows = []
    for pair in PAIRS:
        for r in range(3):
            u = dict(pair=pair, r=r, levels={})
            for m in LEVELS:
                tf, cf = out / 't2v' / f'p{pair}_r{r}_m{m}.npz', out / 'train' / f'p{pair}_r{r}_m{m}.json'
                if not (tf.exists() and cf.exists()):
                    continue
                v = np.load(tf)
                assert all(v[k].shape == (TAIL,) for k in v.files)
                keys = [f'A{i}' for i in range(8)] + [f'B{i}' for i in range(4)]
                D = [[dist(v[a], v[b]) for b in keys] for a in keys]
                train = np.concatenate([zs[n]['pool'][zs[n][f'A_m{m}_r{r}']] for n in PAIRS[pair]])
                l1, l2 = lexical(train)
                res = json.loads(cf.read_text())
                rows.append(dict(pair=pair, r=r, m=m, L1=l1, L2=l2, ce=res['ce'], c4_ce=res['c4_ce'],
                                 test_ce=res['test_ce'], dist12=D))
    Path(dest).write_text(json.dumps(test(rows), indent=1))


def t2v_from(D):
    D = np.asarray(D)
    iu = lambda k, o: [D[o + i, o + j] for i in range(k) for j in range(i + 1, k)]
    return float(np.mean(iu(8, 0))), float(np.mean(iu(4, 8)))


def test(rows):
    units = []
    for pair in PAIRS:
        for r in range(3):
            u = dict(pair=pair, r=r, levels={})
            for row in rows:
                if row['pair'] == pair and row['r'] == r:
                    a, b = t2v_from(row['dist12'])
                    row['t2v_A'], row['t2v_B'] = a, b
                    u['levels'][row['m']] = row
            u['complete'] = len(u['levels']) == 8
            units.append(u)
    done = [u for u in units if u['complete']]
    S = dict(coverage=dict(candidates=len(rows), complete_units=len(done), planned_units=6), rows=rows)
    if len(done) < 6:
        S['status'] = 'INCOMPLETE: family not tested (PREREG execution rules)'
        print(json.dumps(S['coverage']))
        return S
    pick = lambda u, k: max(LEVELS, key=lambda m: (u['levels'][m][k], -m))
    rho, d_rand, d_lex, d_l2, per = [], [], [], [], []
    for u in done:
        L = u['levels']
        rho.append(float(spearmanr([L[m]['t2v_A'] for m in LEVELS], [L[m]['t2v_B'] for m in LEVELS])[0]))
        st, sl, s2 = pick(u, 't2v_A'), pick(u, 'L1'), pick(u, 'L2')
        d_rand.append(L[st]['ce'] - L[8]['ce'])
        d_lex.append(L[st]['ce'] - L[sl]['ce'])
        d_l2.append(L[st]['ce'] - L[s2]['ce'])
        per.append(dict(pair=u['pair'], r=u['r'], t2v_pick=st, L1_pick=sl, L2_pick=s2,
                        t2v_range=max(L[m]['t2v_A'] for m in LEVELS) - min(L[m]['t2v_A'] for m in LEVELS),
                        rho_AB=rho[-1],
                        rho_t2v_ce=float(spearmanr([L[m]['t2v_A'] for m in LEVELS], [L[m]['ce'] for m in LEVELS])[0]),
                        rho_L1_ce=float(spearmanr([L[m]['L1'] for m in LEVELS], [L[m]['ce'] for m in LEVELS])[0]),
                        ce_by_level=[L[m]['ce'] for m in LEVELS], t2v_by_level=[L[m]['t2v_A'] for m in LEVELS]))
    gate = bool(np.median(rho) >= 0.7 and sum(x >= 0.5 for x in rho) >= 5 and all(p['t2v_range'] > 0 for p in per))
    ce = np.concatenate([np.asarray([u['levels'][m]['ce'] for m in LEVELS]) - np.mean([u['levels'][m]['ce'] for m in LEVELS]) for u in done])
    zt = [z([u['levels'][m]['t2v_A'] for m in LEVELS]) for u in done]
    zl = np.concatenate([z([u['levels'][m]['L1'] for m in LEVELS]) for u in done])
    b = beta(ce, np.concatenate(zt), zl)
    rng = np.random.default_rng(19042)
    perms = [beta(ce, np.concatenate([rng.permutation(t) for t in zt]), zl) for _ in range(10000)]
    p3 = (1 + sum(x <= b for x in perms)) / 10001
    w1, w2 = sum(x < 0 for x in d_rand), sum(x < 0 for x in d_lex)
    ps = [sign_p(w1, 6), sign_p(w2, 6), p3]
    adj = holm(ps)
    means = [float(np.mean(d_rand)), float(np.mean(d_lex)), b]
    names = ['H1_beats_random', 'H2_beats_unigram_entropy', 'H3_validity_beyond_lexical']
    S['gate'] = dict(passed=gate, rho_AB=rho, median=float(np.median(rho)))
    S['tests'] = {n: dict(p=ps[i], holm_p=adj[i], estimate=means[i],
                          supported=bool(gate and adj[i] <= 0.05 and means[i] < 0)) for i, n in enumerate(names)}
    S['tests']['H1_beats_random'].update(wins=w1, n=6, delta=d_rand, ci95=boot(d_rand, 19043))
    S['tests']['H2_beats_unigram_entropy'].update(wins=w2, n=6, delta=d_lex, ci95=boot(d_lex, 19043))
    S['descriptive'] = dict(L2_delta=d_l2, L2_wins=sum(x < 0 for x in d_l2), L2_mean=float(np.mean(d_l2)),
                            units=per,
                            mean_ce_by_level=[float(np.mean([u['levels'][m]['ce'] for u in done])) for m in LEVELS],
                            mean_c4_by_level=[float(np.mean([u['levels'][m]['c4_ce'] for u in done])) for m in LEVELS],
                            mean_t2v_by_level=[float(np.mean([u['levels'][m]['t2v_A'] for u in done])) for m in LEVELS],
                            mean_L1_by_level=[float(np.mean([u['levels'][m]['L1'] for u in done])) for m in LEVELS])
    S['status'] = 'COMPLETE'
    print(json.dumps({k: S[k] for k in ('coverage', 'gate', 'tests')}, indent=1))
    return S


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
