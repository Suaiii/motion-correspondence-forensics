"""Describe readout flips by pre-existing original-view strata; no new model calls."""
import numpy as np

from collect import MASKS, read_mask
from material import ROOT, check, free, load_material, pin, read, sha, snapshot, strata
from paired import HELD, REAL, MODELS, SEEDS, VIEWS, endpoint, subsets, take
from rates import cutoffs


def slices(ids, groups):
    index = {x: j for j, x in enumerate(ids)}
    by_field = {}
    for source, field, keys in groups:
        if source not in (*HELD, REAL) or not field.startswith(('mean_motion_', 'dark_border_gap_')):
            continue
        ix = np.array([index[k] for k in keys if k in index], dtype=np.int64)
        if len(ix):
            by_field.setdefault(field, {})[source] = ix
    return by_field


def records(scores, cut, per_field, population):
    pred = {mask: scores[mask] > cut for mask in MASKS}
    out = {}
    for field, groups in per_field.items():
        out[field] = {}
        for g, ix in groups.items():
            good = pred['empty'][ix] == (g != REAL)
            row = dict(n=len(ix), positive=int(pred['empty'][ix].sum()))
            for mask in ('edge', 'center'):
                other = pred[mask][ix] == (g != REAL)
                lost, corrected = int((good & ~other).sum()), int((~good & other).sum())
                row[mask] = [lost, corrected]
            out[field][g] = row
    for col in ('mean_motion', 'dark_border_gap'):
        lo, hi = (out[col + side] for side in ('_at_or_below', '_above'))
        for g in (*HELD, REAL):
            sub = [x[g] for x in (lo, hi) if g in x]
            for key, original in [('n', 'n'), ('positive', 'hits')]:
                check(sum(q[key] for q in sub) == population['empty']['groups'][g][original], 'bin size')
            for mask in ('edge', 'center'):
                overall = population[mask]['groups'][g]
                check([sum(x[mask][j] for x in sub) for j in (0, 1)] ==
                      [overall['added_error'], overall['corrected']], 'flip counts')
    return out


def summarize(runs):
    result = {}
    for field, strata0 in runs[0].items():
        groups = [g for g in HELD if g in strata0]
        result[field] = layer = {'n': {g: stats['n'] for g, stats in strata0.items()}}
        for pop, keys in [('real', [REAL]), ('held', groups)]:
            vals = [run[field][g] for run in runs for g in keys]
            check(vals and all(x['n'] > 0 for x in vals), 'empty bin')
            block = {'empty': float(np.mean([x['positive']/x['n'] for x in vals]))}
            for mask in ('edge', 'center'):
                lost, corrected = np.mean([[a/x['n'] for a in x[mask]] for x in vals], axis=0)
                block[mask] = dict(lost=float(lost), corrected=float(corrected),
                                   positive_delta=float((corrected-lost) * (-1 if pop == 'real' else 1)))
            layer[pop] = block
    return result


def main():
    import torch
    torch.set_num_threads(2)
    free(ROOT)
    source = ROOT/'control/masks'
    receipt = read(source/'receipt.json')
    check(receipt['verified'] and receipt['empty_flips'] == 0 and
          receipt['files']['cells'] == sha(source/'cells.json') and
          receipt['release'] == sha(ROOT/'train/control-masks.json'), 'mask review')
    parent = read(source/'cells.json')
    seals = {(m['seed'], m['arm'], m['view']): m
             for m in read(ROOT/'train/control-masks.json')['endpoints']}
    rows, _ = load_material()
    sets = subsets(rows)
    groups = list(strata(rows))
    samples = {v: sorted(set(sets[v]) & set(sets['scale320'])) for v in VIEWS}
    selections = {v: slices(ids, groups) for v, ids in samples.items()}
    hashes = read(ROOT/'control/full/receipt.json')['views']
    cells = {}
    summary = {}
    for arm in MODELS:
        for seed in SEEDS:
            data, _ = endpoint(seed, arm, VIEWS, hashes, sets)
            cut = cutoffs(take(data['clean'], sets['calibration']))[0]
            for v, ids in samples.items():
                key = f'{seed}/{arm}/{v}'
                scores, _ = read_mask(seed, arm, v, rows, ids, take(data[v], ids), cut,
                                      seals[seed, arm, v], receipt['mask_code'])
                cells[key] = records(scores, cut, selections[v], parent[key])
        for v in VIEWS:
            summary[f'{arm}/{v}'] = summarize([cells[f'{s}/{arm}/{v}'] for s in SEEDS])
    d = ROOT/'control/mask_groups'
    d.mkdir(exist_ok=True)
    for k, table in [('cells', cells), ('summary', summary)]:
        pin(d/(k+'.json'), table)
    pin(d/'receipt.json', dict(verified=True, commit=snapshot()['commit'],
        parent=sha(source/'receipt.json'), cells=sha(d/'cells.json'), summary=sha(d/'summary.json'),
        n=len(cells), fields=list(next(iter(summary.values()))),
        bins='Original per-source development median; ties below. No watermark annotations.',
        cell_counts='n, original positive, [lost correct decisions, rescued wrong decisions] per mask',
        macro='Average within seed and represented source groups; held excludes Pika and WildScrape.'))
    print(len(cells), 'mask panels, all subgroup totals reconciled')


if __name__ == '__main__':
    main()
