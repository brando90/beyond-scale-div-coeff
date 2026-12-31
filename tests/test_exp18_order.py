"""Deterministic tests for the matched-order protocol, including cold archive replay."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = next((ROOT / 'experiments').glob('18_matched_token_order*'), ROOT / 'exp18')
sys.path.insert(0, str(EXP))
from analyze import analyze, batch_ids, contrasts, distance, holm, sign_tail
from collect import intervene, bigrams
from verify_numbers import verify


def test_intervention_and_adjacent_pairs():
    x = np.array([[4,6,2,6,4,8,5,0], [9,3,7,0,0,0,0,0], [0]*8, [1]+[0]*7])
    mask = (x != 0).astype(int)
    y = intervene(x, mask, 0)
    assert np.array_equal(y, intervene(x, mask, 0))
    assert not np.array_equal(x[0], y[0])
    assert np.array_equal(y[1:], x[1:])
    assert np.array_equal(x[:, [0,6,7]], y[:, [0,6,7]])
    assert np.array_equal(np.sort(x), np.sort(y))
    assert bigrams(x,mask) == [8,8]
    assert bigrams(np.array([[1,1,1],[1,1,1]]), np.ones((2,3))) == [1,4]


def test_partition_and_cosine_bounds():
    assert sorted(j for k in range(10) for j in batch_ids(k)) == list(range(40))
    a, b = np.eye(2)
    assert distance(a,a) == 0
    assert distance(a,b) == pytest.approx(1)
    with pytest.raises(ValueError):
        distance(a,np.zeros(2))


def test_hand_calculated_contrasts_and_no_self_pairs():
    d = np.zeros((8,8))
    d[:4,4:] = d[4:,:4] = 1
    assert contrasts(d)['order'] == 1
    assert contrasts(d)['gap_S'] == 0
    for i in range(4):
        d[i,i+4] = d[i+4,i] = 0
    assert contrasts(d)['order'] == 1
    d.fill(0)
    d[0:2,2:4] = d[2:4,0:2] = .5
    d[4:6,6:8] = d[6:8,4:6] = .25
    v = contrasts(d)
    assert (v['order'],v['gap_N'],v['gap_S'],v['attenuation']) == (0,.5,.25,.25)


def test_one_sided_tail_holm_ties_and_incomplete_inputs():
    assert [sign_tail(w) for w in [0,9,10]] == [1,11/1024,1/1024]
    np.testing.assert_allclose(holm([.04,.01,.3,.01]), [.08,.04,.3,.04])
    with pytest.raises(ValueError):
        analyze({'blocks_5': []}, {})


def test_exp18_receipts_and_locked_analysis():
    verify(EXP)
