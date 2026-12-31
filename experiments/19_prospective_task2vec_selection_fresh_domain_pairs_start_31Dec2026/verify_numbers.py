"""Replay the archived Experiment 19 analyses from recorded distances and losses."""

import argparse
import importlib.util
import json
from math import isclose, isfinite
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('exp19_analyze', HERE / 'analyze.py')
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

SENSITIVITY = 'summary_sensitivity_h200_m8.json'
CELLS = {(pair, r, m) for pair in A.PAIRS for r in range(3) for m in A.LEVELS}
RANDOM_CELLS = {cell for cell in CELLS if cell[2] == 8}
VECTOR_KEYS = {f'A{i}' for i in range(8)} | {f'B{i}' for i in range(4)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, where):
    """Check the entire replay, including keys and lengths, with a tolerance for BLAS."""
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and actual.keys() == expected.keys(), where)
        for key, value in actual.items():
            compare(value, expected[key], f'{where}.{key}')
    elif isinstance(actual, list):
        require(isinstance(expected, list) and len(actual) == len(expected), where)
        for i, value in enumerate(actual):
            compare(value, expected[i], f'{where}[{i}]')
    elif isinstance(actual, float):
        require(type(expected) in (int, float) and isclose(actual, expected, rel_tol=0, abs_tol=1e-9), where)
    else:
        require(type(actual) is type(expected) and actual == expected, where)


def by_cell(rows, expected, label):
    indexed = {}
    for row in rows:
        cell = tuple(row[key] for key in ('pair', 'r', 'm'))
        require(all(type(value) is int for value in cell) and cell in expected, f'{label}: invalid cell {cell}')
        require(cell not in indexed, f'{label}: duplicate cell {cell}')
        indexed[cell] = row
    missing = expected - indexed.keys()
    require(not missing, f'{label}: missing cells {sorted(missing)}')
    return indexed


def verify(path=HERE / 'summary.json'):
    path = Path(path)
    archived = json.loads(path.read_text())
    rows = [{k: v for k, v in row.items() if k not in ('t2v_A', 't2v_B')} for row in archived['rows']]
    by_cell(rows, CELLS, path.name)
    for row in rows:
        distances = row['dist12']
        require(len(distances) == 12 and all(len(line) == 12 for line in distances), 'expected a 12×12 distance matrix')
        values = [row[k] for k in ('L1', 'L2', 'ce', 'c4_ce')]
        values.extend(v for line in distances for v in line)
        require(all(type(v) in (int, float) and isfinite(v) for v in values), 'non-finite or invalid replay input')
    replay = A.test(rows)
    compare(replay, archived, path.name)
    return replay


def verify_bundle(directory=HERE):
    primary, sensitivity = (verify(directory / name) for name in ('summary.json', SENSITIVITY))
    main_rows = by_cell(primary['rows'], CELLS, 'primary analysis')
    sensitivity_rows = by_cell(sensitivity['rows'], CELLS, 'sensitivity analysis')

    receipts = json.loads((directory / 'receipts.json').read_text())
    train = by_cell(receipts['train'], CELLS, 'training receipts')
    vectors = by_cell(receipts['t2v'], CELLS, 'embedding receipts')
    common_hardware = by_cell(receipts['t2v_sensitivity_h200_m8'], RANDOM_CELLS, 'sensitivity receipts')
    for cell, row in main_rows.items():
        other = sensitivity_rows[cell]
        allowed = {'dist12', 't2v_A', 't2v_B'} if cell in RANDOM_CELLS else set()
        require(row.keys() == other.keys() and all(row[k] == other[k] for k in row.keys() - allowed),
                f'sensitivity changed unrelated inputs at {cell}')

        receipt = train[cell]
        pair, r, m = cell
        require(receipt['seed'] == 193000 + 100 * pair + 10 * r + m and receipt['tokens'] == 1638400,
                f'training budget or seed differs at {cell}')
        require(set(receipt['test_ce']) == set(A.PAIRS[pair]), f'training domains differ at {cell}')
        for key in ('ce', 'c4_ce', 'test_ce'):
            compare(row[key], receipt[key], f'training receipt {cell}.{key}')
        # The original training receipt averaged two float32 domain means.
        equal_domain_ce = float(np.mean(list(receipt['test_ce'].values()), dtype=np.float32))
        compare(row['ce'], equal_domain_ce, f'equal-domain loss at {cell}')
        require(receipt['gpu'] == 'NVIDIA H200', f'training hardware differs at {cell}')

    for label, source in [('primary', vectors), ('sensitivity', common_hardware)]:
        for cell, receipt in source.items():
            hashes = receipt['vectors']
            require(hashes.keys() == VECTOR_KEYS and all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes.values()),
                    f'{label}: missing or malformed vector identifiers at {cell}')
            expected = ('NVIDIA RTX A4000', '2.5.1+cu124', '4.57.6') if label == 'primary' and cell in RANDOM_CELLS else (
                'NVIDIA H200', '2.7.0+cu126', '4.55.4')
            require(tuple(receipt[k] for k in ('gpu', 'torch', 'transformers')) == expected,
                    f'{label}: hardware or software differs at {cell}')
    return primary, sensitivity


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', action='store_true', help='verify both summaries and the archive receipt inventory')
    parser.add_argument('summary', nargs='?', type=Path, help='one summary to replay (default: primary)')
    args = parser.parse_args()
    if args.bundle and args.summary:
        parser.error('choose --bundle or a single summary')
    results = verify_bundle() if args.bundle else (verify(args.summary or HERE / 'summary.json'),)
    for result in results:
        print('VERIFIED', json.dumps({k: (v['holm_p'], v['supported']) for k, v in result['tests'].items()}),
              'gate', result['gate']['passed'])
    if args.bundle:
        print('VERIFIED receipts: 48 training, 48 primary embedding, 6 sensitivity embedding')
