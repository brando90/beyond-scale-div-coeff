"""Deterministic checks for the Experiment 19 preregistered analysis helpers."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / 'experiments').glob('19_prospective_task2vec_selection*'))
spec = importlib.util.spec_from_file_location('exp19_analyze', EXP / 'analyze.py')
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def test_sign_test_and_holm():
    assert A.sign_p(6, 6) == 1 / 64
    assert A.sign_p(0, 6) == 1.0
    assert abs(A.sign_p(5, 6) - 7 / 64) < 1e-15
    adj = A.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    assert A.holm([0.5, 0.5, 0.5]) == [1.0, 1.0, 1.0]


def test_lexical_scores():
    rows = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
    l1, l2 = A.lexical(rows)
    assert abs(l1 - 2.0) < 1e-12
    assert abs(l2 - 3 / 6) < 1e-12
    same = np.ones((2, 4), dtype=np.int64)
    assert A.lexical(same) == (0.0, 1 / 6)


def test_distance_and_diversity():
    x = np.array([1.0, 2.0, 3.0])
    assert abs(A.dist(x, x)) < 1e-12
    assert abs(A.dist(x, 2 * x)) < 1e-12
    y = np.array([3.0, 0.0, 0.0])
    assert 0 < A.dist(x, y) <= 1
    assert abs(A.div([x, x, y]) - 2 * A.dist(x, y) / 3) < 1e-12


def test_beta_recovers_coefficient():
    rng = np.random.default_rng(0)
    zt, zl = rng.normal(size=48), rng.normal(size=48)
    ce = -0.3 * zt + 0.1 * zl
    assert abs(A.beta(ce, zt, zl) + 0.3) < 1e-10
    assert abs(A.z([1.0, 2.0, 3.0]).mean()) < 1e-12


def test_committed_summary_replays():
    spec2 = importlib.util.spec_from_file_location('exp19_verify', EXP / 'verify_numbers.py')
    V = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(V)
    R = V.verify(EXP / 'summary.json')
    assert R['coverage'] == dict(candidates=48, complete_units=6, planned_units=6)
    assert R['gate']['passed'] is False
    assert not any(t['supported'] for t in R['tests'].values())
    assert R['tests']['H1_beats_random']['wins'] == 0
    assert R['tests']['H2_beats_unigram_entropy']['wins'] == 2


def test_constant_score_gets_zero_weight():
    assert np.array_equal(A.z([0.2] * 8), np.zeros(8))
    ce = np.arange(16, dtype=float) - 7.5
    zt = np.concatenate([A.z([0.3] * 8), A.z(np.arange(8.0))])
    zl = np.concatenate([A.z(np.arange(8.0)[::-1]), A.z(np.arange(8.0))])
    assert np.isfinite(A.beta(ce, zt, zl))
