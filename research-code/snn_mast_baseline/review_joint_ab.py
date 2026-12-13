"""CPU-only cross-check of A3 and B1 on the same exposed ancestors."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from review_dev996 import (AB, CACHE, DEV, OLD, auc, check, cutoff, layout, load,
                           rates, sha, summarize, tensor_file, verified)

A = AB / 'mech_a/ma_integration_996_v1'
B = AB / 'opt_b/b1_panels_20261213_v3'
PANELS = AB / 'checks/b_readout_panels_20261213_v1'


def open_panel(n, cfg, rows, ref, receipt):
    meta = ref['indices'][str(n)]
    ids = np.load(verified(PANELS / meta['file'], meta['sha256']), allow_pickle=False)
    check(len(ids) == n * 3 and np.all(np.diff(ids) > 0), 'panel order')
    groups = ids[layout(rows, ids)]
    b = load(B / f'results-{n}.json', receipt['cloud_sha256'][f'results-{n}.json'])
    check(not b['space_readout_pass'] and not b['original_reference_pass'], 'B gate')
    with (B / f'per-seed-{n}.csv').open() as f:
        keyed = {(int(z['seed']), z['arm'], z['head']): z for z in csv.DictReader(f)}
    check(len(keyed) == 8 * len(cfg['seeds']), 'CSV rows')
    return groups, keyed, b['completion']


def head_audit(seed, arm, n, keyed, entry, orig, cal):
    delta = []
    with np.load(verified(B / f'{seed}-{arm}.npz', entry['score_sha256']), allow_pickle=False) as z:
        ys, cs = z[f'dev_{n}'], z['cal']
    check(ys.shape == (4, 3, n) and cs.shape == (4, 400), 'B axes')
    check(np.array_equal(ys[0], orig) and np.array_equal(np.sort(cs[0]), np.sort(cal)), 'O cross-replay')
    for y, c, name in zip(ys, cs, ('O', 'G', 'S', 'C')):
        row = keyed[seed, arm, name]
        point = auc(y, np.ones((1, n), dtype=np.int16))[0]
        delta.append(abs(point - float(row['auroc_macro'])))
        for frac, idx in [('0.05', 21), ('0.01', 5)]:
            t = np.sort(c)[-idx]
            check(t == float(row['threshold_' + frac]), 'threshold')
            real, hu, wan = (y > t).mean(1)
            delta.extend(abs(float(row[k + '_' + frac]) - value) for k, value in
                         [('fpr', real), ('hunyuan', hu), ('wan', wan), ('macro_recall', (hu+wan)/2)])
    return max(delta)


def assess(scores, cal, w, cw):
    metrics = {'auc': auc(scores, w)}
    for f, k in [('5', 21), ('1', 5)]:
        fixed = rates(scores, w, np.sort(cal)[-k])
        metrics['fpr' + f] = fixed[0]
        metrics['recall' + f] = fixed[1:].mean(0)
    threshold, _ = cutoff(cal, cw, .05)
    recal = rates(scores, w, threshold)
    metrics['cal_fpr5'] = recal[0]
    metrics['cal_recall5'] = recal[1:].mean(0)
    eq = rates(scores, w, *cutoff(scores[0], w, .05))
    check(np.allclose(eq[0], .05), 'FPR interpolation')
    metrics['equal_recall5'] = eq[1:].mean(0)
    return metrics


def panel(n, cfg, rows, ref, receipt, a3, old, base, slim):
    grouping, keyed, entries = open_panel(n, cfg, rows, ref, receipt)
    rng = np.random.default_rng(cfg['seed'])
    def draw(size):
        return rng.multinomial(size, np.full(size, 1/size), cfg['draws']).astype(np.int16)
    w = np.vstack((np.ones(n, dtype=np.int16), draw(n)))
    cw = np.vstack((np.ones(400, dtype=np.int16), draw(400)))
    sw = draw(len(cfg['seeds']))
    old_layout = layout(rows, slim)
    values, audit, errors = [], [], []
    for si, seed in enumerate(cfg['seeds']):
        arms = []
        for arm in cfg['arms']:
            integral = arm.startswith('i1')
            rec = a3['matrix'][str(seed)][arm]
            if integral:
                oldrec = old['matrix'][str(seed)][arm]['checkpoints']['918']
                check(rec['scores_sha256'] == oldrec['scores_sha256'], 'previous scores')
            else:
                check(rec['audit']['pass_'] and rec['audit']['tau_inactive'] and rec['visits'] == 57840, 'A3 endpoints')
            root = Path(old['run']) if integral else A
            path = root / 'curves' / f'seed{seed}' / arm / 'update918/scores.npz'
            with np.load(verified(path, rec['scores_sha256']), allow_pickle=False) as z:
                ids, cal, y = z['dev_indices'], z['calibration'], z['exact']
            check(np.array_equal(ids, base if integral else slim), 'global score identity')
            check(cal.shape == (400,) and y.shape == ids.shape and np.isfinite(y).all() and np.isfinite(cal).all(), 'scores')
            loc = np.searchsorted(ids, grouping)
            check(np.array_equal(ids[loc], grouping), 'role mapping')
            scores = y[loc]
            if integral:
                errors.append(head_audit(seed, arm, n, keyed, entries[f'{seed}/{arm}'], scores, cal))
            oldscore = y[np.searchsorted(ids, slim)][old_layout]
            a = auc(oldscore, np.ones((1, 996), dtype=np.int16))[0]
            errors.append(abs(a - a3['metrics']['auc/macro'][arm]['by_seed'][si]))
            arms.append(assess(scores, cal, w, cw))
        values.append(arms)
    check(max(errors) <= 1e-12, 'A3/B1 original point reproduction')
    metrics = {}
    for key in values[0][0]:
        x = np.asarray([[v[key] for v in arm] for arm in values]).transpose(1, 0, 2)
        dd, dc = x[0]-x[1], x[2]-x[3]
        contrasts = dict(zip(cfg['arms'], x))
        contrasts.update(delta_D=dd, delta_C=dc, interaction=dd-dc, i1d1_minus_i0d0=x[0]-x[3],
                         discrete_integral=x[0]-x[2], discrete_no_integral=x[1]-x[3])
        metrics[key] = {k: summarize(v, sw) for k, v in contrasts.items()}
        for arm in ['i1d1', 'i1d0']:
            rk = {'auc':'auc_O', 'fpr5':'0.05_fpr_O', 'recall5':'0.05_macro_O',
                  'fpr1':'0.01_fpr_O', 'recall1':'0.01_macro_O'}.get(key)
            if rk:
                audit.append(abs(metrics[key][arm]['point']-ref['original'][str(n)][arm][rk]))
    check(max(audit) <= 1e-12, 'O original panel')
    passed = all(metrics['auc'][k]['ci95'][0] > 0 and metrics['auc'][k]['loo'][0] > 0 for k in ('delta_D','interaction'))
    return dict(ancestors=n, integration_gate=passed, max_abs_prior_error=max(errors+audit), metrics=metrics)


def main(path, commit):
    torch.set_num_threads(1)
    cfg = json.loads(path.read_text()); dest = Path(cfg['run'])
    check(path.resolve().parent == dest.resolve(), 'run identity')
    verified(dest / 'review_dev996.py', cfg['helper'])
    a3 = load(A / 'final-summary.json', cfg['a_summary'])
    old = load(OLD / 'clean-summary.json', cfg['summary_sha256'])
    receipt = load(dest / 'B1_PANELS_RECEIPT.json', cfg['b_receipt'])
    for name, sig in receipt['cloud_sha256'].items():
        verified(B / name, sig)
    coverage = json.loads((B / 'coverage-review.json').read_text())
    check(coverage['qualified_id_order_sha256'] == receipt['coverage']['qualified_id_order_sha256'] and
          coverage['qualified_intersection_ancestors'] == 85, 'candidate identity')
    ref = load(PANELS / 'reference.json', cfg['panels'])
    check(a3['seeds'] == old['paired_seeds'] == cfg['seeds'] == ref['paired_seeds'], 'paired seeds')
    rows = tensor_file(CACHE / 'dense.pt', cfg['cache_sha256'])['rows']
    base = np.array([i for i,r in enumerate(rows) if r['split'] == DEV])
    slim = np.load(verified(AB / 'checks/dev996_20261213_v1/dev_indices.npy', cfg['input_index']), allow_pickle=False)
    results = {}
    for n in (cfg['primary'], cfg['sensitivity']):
        results[n] = panel(n, cfg, rows, ref, receipt, a3, old, base, slim)
        print('verified', n, flush=True)
    result = dict(commit=commit, run=cfg['run'], config_sha256=sha(path), script_sha256=sha(Path(__file__)),
                  draws=cfg['draws'], arm_count=56, b_heads_per_panel=112, panels=results)
    with (dest / 'result.json').open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
