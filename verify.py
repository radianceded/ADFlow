"""Check the published tables against the individual runs using only Python 3."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'experiments'


def rows(filename):
    with (ROOT / filename).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def close(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError(f'Mismatch {a} vs {b}')


def key(row):
    return tuple(row[k] for k in ('subset', 'model', 'n', 'time_s', 'unit'))


def verify_predictions():
    groups = defaultdict(list)
    for row in rows('results/seed.csv'):
        groups[key(row)].append(row)
    summary = rows('results/summary.csv')
    assert len(summary) == len(groups) == 40
    for ref in summary:
        group = groups.pop(key(ref))
        assert sorted(int(r['seed']) for r in group) == [17, 29, 43]
        for metric in ('ADE', 'FDE'):
            values = [float(r[f'min{metric}20']) for r in group]
            close(statistics.mean(values), ref[f'mean_{metric}'])
            close(statistics.stdev(values), ref[f'sd_{metric}'])
    assert not groups
    print('40 prediction summaries, 120 runs by horizon OK')


def verify_control():
    groups = defaultdict(list)
    for row in rows('mpc/summary.csv'):
        groups[row['road'], row['speed'], row['method']].append(row)
    summary = rows('results/control.csv')
    assert len(groups) == len(summary) == 8
    for ref in summary:
        runs = groups.pop((ref['road'], ref['speed_mps'], ref['method']))
        assert sorted(int(r['offset_sign']) for r in runs) == [-1, 0, 1]
        close(sum(int(r['steps']) for r in runs), ref['steps'])
        close(statistics.mean(float(r['mean_abs_m']) for r in runs), ref['mean_lateral_abs_m'])
        close(max(float(r['max_abs_m']) for r in runs), ref['max_lateral_abs_m'])
    assert not groups and sum(int(r['steps']) for r in summary) == 5496
    print('24 control runs, 5496 steps OK')


if __name__ == '__main__':
    verify_predictions()
    verify_control()
    batches = rows('results/distill.csv')
    assert len(batches) == 12 and sum(int(r['candidates']) for r in batches) == 61440
    updates = rows('led_cuda/updates.csv')
    assert len(updates) == 24 and all(float(r['probe_delta_l2']) > 0 for r in updates)
    print('12 distillation batches, 24 LED updates OK')
