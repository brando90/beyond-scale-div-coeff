"""Offline replay: recompute every Experiment 19 test from the stored distance matrices in summary.json."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('exp19_analyze', HERE / 'analyze.py')
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def verify(path=HERE / 'summary.json'):
    S = json.loads(Path(path).read_text())
    rows = [{k: v for k, v in r.items() if k not in ('t2v_A', 't2v_B')} for r in S['rows']]
    R = A.test(rows)
    assert R['coverage'] == S['coverage'], (R['coverage'], S['coverage'])
    assert R['gate'] == S['gate']
    for name, t in S['tests'].items():
        assert R['tests'][name]['supported'] == t['supported'], name
        for key in ('p', 'holm_p', 'estimate'):
            # Least squares may differ in the last bits across BLAS builds.
            assert abs(R['tests'][name][key] - t[key]) < 1e-9, (name, key)
    for old, new in zip(S['rows'], R['rows']):
        assert abs(old['t2v_A'] - new['t2v_A']) < 1e-12 and abs(old['t2v_B'] - new['t2v_B']) < 1e-12
    return R


if __name__ == '__main__':
    R = verify()
    print('VERIFIED', json.dumps({k: (v['holm_p'], v['supported']) for k, v in R['tests'].items()}), 'gate', R['gate']['passed'])
