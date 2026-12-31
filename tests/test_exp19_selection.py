"""Deterministic checks for the Experiment 19 preregistered analysis helpers."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / 'experiments').glob('19_prospective_task2vec_selection*'), ROOT / 'exp19')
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


@pytest.fixture(scope='module')
def verifier():
    spec = importlib.util.spec_from_file_location('exp19_verify', EXP / 'verify_numbers.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    return verifier


@pytest.fixture(scope='module')
def archived_fixture():
    rows = []
    for pair in (1, 2):
        for r in range(3):
            for m in range(1, 9):
                # Task2Vec picks m=1 and always wins. Only the B ranking controls the gate.
                distances = [[0.0] * 12 for _ in range(12)]
                for i in range(12):
                    for j in range(i + 1, 12):
                        value = (9 - m) / 10 if j < 8 else (m / 10 if i >= 8 else 0.5)
                        distances[i][j] = distances[j][i] = value
                domain_losses = np.array([m - 0.3, m + 0.3], dtype=np.float32)
                rows.append(dict(pair=pair, r=r, m=m, L1=float(m % 3), L2=m / 10,
                                 ce=float(domain_losses.mean()), c4_ce=float(m + 1), dist12=distances,
                                 test_ce=dict(zip(A.PAIRS[pair], map(float, domain_losses)))))
    return A.test(rows)


def write_summary(tmp_path, summary):
    path = tmp_path / 'summary.json'
    path.write_text(json.dumps(summary))
    return path


def test_complete_replay_keeps_failed_gate(archived_fixture, verifier, tmp_path):
    result = verifier.verify(write_summary(tmp_path, archived_fixture))
    assert result['coverage'] == dict(candidates=48, complete_units=6, planned_units=6)
    assert result['gate']['passed'] is False
    random = result['tests']['H1_beats_random']
    assert (random['wins'], random['n'], random['estimate']) == (6, 6, -7.0)
    assert random['holm_p'] <= 0.05
    assert not any(t['supported'] for t in result['tests'].values())


def test_supported_comparison_requires_passing_gate(archived_fixture):
    rows = copy.deepcopy(archived_fixture['rows'])
    for row in rows:
        for i in range(8, 12):
            for j in range(i + 1, 12):
                row['dist12'][i][j] = row['dist12'][j][i] = (9 - row['m']) / 10
    result = A.test(rows)
    assert result['gate']['passed']
    assert result['tests']['H1_beats_random']['supported']


@pytest.mark.parametrize('fault, message', [
    ('missing', 'missing cells'),
    ('duplicate', 'duplicate cell'),
    ('matrix', 'distance matrix'),
    ('nan', 'replay input'),
    ('delta', 'delta'),
    ('gate', 'gate.passed'),
])
def test_replay_rejects_invalid_or_modified_records(archived_fixture, verifier, tmp_path, fault, message):
    recorded = copy.deepcopy(archived_fixture)
    rows = recorded['rows']
    if fault == 'missing':
        rows.pop()
    elif fault == 'duplicate':
        rows[-1] = rows[0]
    elif fault == 'matrix':
        rows[0]['dist12'].pop()
    elif fault == 'nan':
        rows[0]['ce'] = float('nan')
    elif fault == 'delta':
        recorded['tests']['H1_beats_random']['delta'].pop()
    else:
        recorded['gate']['passed'] = True
    with pytest.raises(ValueError, match=message):
        verifier.verify(write_summary(tmp_path, recorded))


def test_bundle_checks_receipt_coverage_and_float32_losses(archived_fixture, verifier, tmp_path):
    write_summary(tmp_path, archived_fixture)
    (tmp_path / verifier.SENSITIVITY).write_text(json.dumps(archived_fixture))
    train, primary, sensitivity = [], [], []
    for row in archived_fixture['rows']:
        pair, r, m = row['pair'], row['r'], row['m']
        cell = dict(pair=pair, r=r, m=m)
        train.append(dict(cell, seed=193000 + 100 * pair + 10 * r + m, tokens=1638400,
                          gpu='NVIDIA H200', **{k: row[k] for k in ('ce', 'c4_ce', 'test_ce')}))
        vectors = {key: '0' * 64 for key in verifier.VECTOR_KEYS}
        common = dict(cell, gpu='NVIDIA H200', torch='2.7.0+cu126', transformers='4.55.4', vectors=vectors)
        if m == 8:
            sensitivity.append(common)
            primary.append(dict(common, gpu='NVIDIA RTX A4000', torch='2.5.1+cu124', transformers='4.57.6'))
        else:
            primary.append(common)
    receipts = dict(train=train, t2v=primary, t2v_sensitivity_h200_m8=sensitivity)
    path = tmp_path / 'receipts.json'
    path.write_text(json.dumps(receipts))
    assert len(verifier.verify_bundle(tmp_path)) == 2
    sensitivity.pop()
    path.write_text(json.dumps(receipts))
    with pytest.raises(ValueError, match='sensitivity receipts: missing cells'):
        verifier.verify_bundle(tmp_path)


def test_constant_score_gets_zero_weight():
    assert np.array_equal(A.z([0.2] * 8), np.zeros(8))
    ce = np.arange(16, dtype=float) - 7.5
    zt = np.concatenate([A.z([0.3] * 8), A.z(np.arange(8.0))])
    zl = np.concatenate([A.z(np.arange(8.0)[::-1]), A.z(np.arange(8.0))])
    assert np.isfinite(A.beta(ce, zt, zl))
