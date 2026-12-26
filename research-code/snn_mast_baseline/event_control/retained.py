"""Reconcile CRF recall differences with mutually exclusive clean decisions."""
import numpy as np
import torch

from material import ROOT, check, free, load_material, name, pin, read, sha, snapshot
from paired import HELD, SEEDS, MODELS, endpoint, subsets, take
from rates import cutoffs


PAIR = ('TD-SD', 'SD-OD', 'TD-OD', 'TC-SC', 'SC-OC', 'TC-OC',
        'TD-TC', 'SD-SC', 'OD-OC', 'TF-SF', 'TD-TF', 'SD-SF')
VIEWS = ('clean', 'crf32')
PARTS = ('both', 'left_only', 'right_only', 'neither')


def partition(a0, ap, b0, bp):
    """Each row is a fake clip. Contributions use the full source denominator."""
    masks = (a0 & b0, a0 & ~b0, ~a0 & b0, ~a0 & ~b0)
    stats = {}
    for label, ix in zip(PARTS, masks):
        x, y = ap[ix], bp[ix]
        stats[label] = dict(n=len(x), left=int(x.sum()), right=int(y.sum()),
                            left_only=int(sum(x&~y)), right_only=int(sum(y&~x)))
    check(sum(v['n'] for v in stats.values()) == len(a0), 'population changed')
    check(sum(v['left_only']-v['right_only'] for v in stats.values()) ==
          int(ap.sum())-int(bp.sum()), 'CRF difference')
    return stats


def aggregate(cells):
    out = {}
    for p in PAIR:
        rows = [cells[f'{s}/{p}'][g] for s in SEEDS for g in HELD]
        stats = {}
        for part in PARTS:
            rate = []
            eligible = []
            for record in rows:
                den = sum(q['n'] for q in record.values())
                q = record[part]
                rate.append((q['left'] - q['right']) / den)
                if q['n']:
                    eligible.append([q['left']/q['n'], q['right']/q['n']])
            stats[part] = dict(contribution=float(np.mean(rate)),
                nonempty=len(eligible), min_n=min(t[part]['n'] for t in rows),
                conditional=np.mean(eligible, axis=0).tolist() if eligible else None,
                seed_n=[sum(cells[f'{s}/{p}'][g][part]['n'] for g in HELD) for s in SEEDS])
        out[p] = stats
    return out


def main():
    torch.set_num_threads(2)
    free(ROOT)
    version = snapshot()
    rows, _ = load_material()
    sets = subsets(rows)
    paired = ROOT/'control/paired'
    receipt = read(paired/'receipt.json')
    check(receipt['n_models'] == 24 and receipt['checked'] and all(
        sha(paired/(key+'.json')) == receipt['files'][key] for key in ('means','common')), 'paired release')
    means = read(paired/'means.json')
    common = read(paired/'common.json')
    ids = sets['crf32']
    labels = np.array([name(rows[i]) for i in ids])
    cells = {}
    for seed in SEEDS:
        raw = {}
        for arm in MODELS[:8]:
            scores, _ = endpoint(seed, arm, VIEWS, receipt['views'], sets)
            cut = cutoffs(take(scores['clean'], sets['calibration']))[0]
            raw[arm] = [take(scores[v], ids)>cut for v in VIEWS]
        for p in PAIR:
            left, right = p.split('-')
            key = f'{seed}/{p}'
            cells[key] = {}
            for g in HELD:
                stats = partition(*(z[labels==g] for z in (*raw[left], *raw[right])))
                if key in common:
                    check([stats['both'][k] for k in ('n','left','right')] ==
                          [common[key][g][k] for k in ('n',left,right)], 'joint hits differ')
                cells[key][g] = stats
    summary = aggregate(cells)
    for p, stats in summary.items():
        left, right = p.split('-')
        delta = sum(t['contribution'] for t in stats.values())
        check(abs(delta - (means['crf32'][left]['raw']['recall'] -
                           means['crf32'][right]['raw']['recall'])) < 1e-12, 'aggregate difference')
        print(p, round(delta*100,3), *(round(t['contribution']*100,3) for t in stats.values()))
    dest = ROOT/'control/retained'
    dest.mkdir(exist_ok=True)
    pin(dest/'cells.json',cells)
    pin(dest/'summary.json',summary)
    pin(dest/'receipt.json',dict(verified=True,commit=version['commit'],seeds=SEEDS,models=MODELS[:8],
        parent=sha(paired/'receipt.json'),cells=sha(dest/'cells.json'),summary=sha(dest/'summary.json'),
        rule='Clean labels: both, only left/right, neither detected. Conditional means exclude empty cells. '
             'Contributions use all clips in each source and sum to the CRF32 macro difference.'))


if __name__ == '__main__':
    main()
