"""Render B4 D / O operating points from pinned A-R2 and B6 Git tables.

Run from the repository root with both branches fetched. Data rows refer to the
same held-out target clip when changing training source. Rates are percentages,
AUROC is in [0,1]. This script does not score videos or pool the two panels.
"""
import csv
from statistics import mean
import subprocess
import sys

A = '417dac29d6e4a2d3d3cc5d32134cc86f1424bfbe'
B = '3492384d6cbb0828e5cacf4519fc5551c388d44b'
BATCH = 'research/records/2026-12-04-snn-propagation/'
ROLES = {'H': 'HunyuanVideo', 'W': 'Wan2.1'}


def table(revision, path):
    text = subprocess.check_output(['git', 'show', revision + ':' + BATCH + path], text=True)
    return list(csv.DictReader(text.splitlines()))


def main():
    if not __debug__:
        raise ValueError('Run with assertions enabled')
    aa = table(A, 'mechanism-a/AR2_OPERATING_POINTS_20261216.csv')
    bb = table(B, 'optimization-b/B6_OPERATING_POINTS.csv')
    a = {tuple(r[k] for k in ['panel', 'arm', 'view', 'workpoint', 'train_source', 'role']): r for r in aa}
    b = {(r['panel'], r['condition'], r['metric']): float(r['point']) for r in bb}
    assert len(a) == len(aa) == 360 and len(b) == len(bb) == 1248
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['panel_groups', 'arm', 'view', 'threshold', 'transfer_train_to_test',
                     'seen_actual_fpr_pct', 'held_actual_fpr_pct', 'seen_recall_pct', 'held_recall_pct',
                     'recall_gap_pp', 'seen_auroc', 'held_auroc', 'seed_count'])
    for panel in ('989', '993'):
        for point in ('fixed0.05', 'fixed0.01', 'equal5'):
            for view in ('original', 'crf23', 'crf32'):
                for arm in ('i1d1', 'i1d0'):
                    values = {}
                    for train, target in (('H', 'W'), ('W', 'H')):
                        def row(source, role):
                            return a[panel, arm, view, point, source, role]
                        seen, held = row(target, ROLES[target]), row(train, ROLES[target])
                        real_seen, real_held = row(target, 'real'), row(train, 'real')
                        f1, f2, r1, r2 = [float(r['rate_point']) for r in (real_seen, real_held, seen, held)]
                        a1, a2 = float(seen['auroc_point']), float(held['auroc_point'])
                        if point != 'equal5':
                            for f in [f1, f2, r1, r2]:
                                count = f * 14 * int(panel)
                                assert abs(count - round(count)) < 1e-8
                        if view == 'original':
                            checks = [(target, 'auroc/seen', a1), (train, 'auroc/held', a2)]
                            if point == 'equal5':
                                checks.extend([(target, 'matched5/seen', r1), (train, 'matched5/held', r2)])
                            else:
                                prefix = point.removeprefix('fixed') + '/fixed/'
                                checks.extend([(target, prefix + 'seen', r1), (train, prefix + 'held', r2),
                                               (target, prefix + 'fpr', f1), (train, prefix + 'fpr', f2)])
                            for source, metric, value in checks:
                                assert abs(b[panel, f'{arm}/{source}/O', metric] - value) < 1e-12
                        values[train + '->' + target] = (f1, f2, r1, r2, r1-r2, a1, a2)
                    values['macro'] = tuple(map(mean, zip(*values.values())))
                    for direction in ('macro', 'H->W', 'W->H'):
                        rates = values[direction]
                        writer.writerow([panel, arm, view, point, direction,
                                         *[f'{100*x:.6f}' for x in rates[:5]],
                                         *[f'{x:.8f}' for x in rates[5:]], 14])


if __name__ == '__main__':
    main()
