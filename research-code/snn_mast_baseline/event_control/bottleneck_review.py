"""Reconstruct development effects from the sealed A/B scores without any fitting."""
import json
import hashlib
from pathlib import Path
import sys

import numpy as np

from bottleneck_audit import Panel, REAL, SOURCES, VIEWS, require, verified


SEEDS = (17, 29, 43)
GROUPS = SOURCES + [REAL]


def load(path, panel, sha):
    record = json.loads(verified(path/'receipt.json', sha).read_bytes())
    require(record['verified'], 'receipt')
    table = {}
    with np.load(verified(path/'scores.npz', record['scores']), allow_pickle=False) as pack:
        keys = [pack['ids'], pack['cids']]
        require([len(v) for v in keys] == [23557, 10544], 'rows')
        for k in record['runs']:
            cal = panel.align(keys[0], pack[k+'_clean'], panel.cal)
            dev = np.stack([panel.align(ids, pack[k+'_'+v], panel.dev)
                            for ids, v in zip(keys, VIEWS, strict=True)])
            table[k] = (cal, dev)
    return table


def point(panel, cal, dev):
    cut = np.sort(cal)[-51]
    out = {'cut': float(cut)}
    for view, scores in zip(VIEWS, dev, strict=True):
        real = np.sort(scores[~panel.fake])
        threshold = real[-100]
        frac = (100-(real > threshold).sum())/(real == threshold).sum()
        above = (scores > threshold) + frac*(scores == threshold)
        require(abs(above[~panel.fake].sum()-100) < 1e-10, 'empirical FPR')
        auc = (real.searchsorted(scores, 'left')+real.searchsorted(scores, 'right'))/(2.*len(real))
        pred = scores > cut
        rows = [panel.group == k for k in SOURCES]
        hit = [int(pred[g].sum()) for g in rows]
        out[view] = dict(hits=hit, fpr=float(pred[~panel.fake].mean()), low=float(pred[panel.low].mean()),
                         recall=float(np.mean([pred[g].mean() for g in rows])),
                         equal=float(np.mean([above[g].mean() for g in rows])),
                         auc=float(np.mean([auc[g].mean() for g in rows])))
    return out, dev > cut


class Draws:
    """All endpoints in one study share the same ID and whole-seed multiplicities."""
    def __init__(self, panel, rng, n):
        gen = np.random.default_rng(rng)
        self.draw = np.arange(n)

        def counts(m):
            w = gen.multinomial(m, np.full(m, 1/m), size=n)
            require(w.max() < 255, 'overflow')
            return np.ascontiguousarray(w.T, dtype='uint8')

        self.seed = counts(3)/3.
        self.cal = counts(1000)
        self.groups = []
        for g in GROUPS:
            ix = np.where(panel.group == g)[0]
            self.groups.append((ix, counts(len(ix))))

    def rank(self, scores, weights, k):
        order = np.argsort(-scores)
        cum = np.cumsum(weights[order], axis=0, dtype='int16')
        rank = (cum < k).sum(0)
        return scores[order[rank]]

    def prefix(self, scores, weights):
        order = np.argsort(scores)
        cum = np.zeros((len(scores)+1, len(self.draw)), dtype='int16')
        np.cumsum(weights[order], axis=0, out=cum[1:])
        z = scores[order]

        def greater(cut, side='right'):
            return len(z)-cum[z.searchsorted(cut, side=side), self.draw]
        return greater

    def resample(self, cal, dev):
        cut = np.sort(cal)[-51]
        recal = self.rank(cal, self.cal, 51)
        views = []
        for scores in dev:
            ix, counts = self.groups[-1]
            equal = self.rank(scores[ix], counts, 100)
            real = self.prefix(scores[ix], counts)
            over = real(equal)
            frac = (100-over)/(real(equal, 'left')-over)
            require(np.all((frac > 0) & (frac <= 1)), 'equal ties')
            rows = []
            for ix, counts in self.groups[:-1]:
                f = self.prefix(scores[ix], counts)
                gt = f(equal)
                eq = gt+(f(equal, 'left')-gt)*frac
                rows.append(np.stack([f(cut), f(recal), eq])/len(ix))
            views.append(np.vstack([np.mean(rows, axis=0), real(cut)/2000, real(recal)/2000]))
        return np.stack(views)


def recipe(study, arm, repaired=False):
    def repeat(k):
        return [k]*3

    def triple(k):
        return [k+'_'+str(seed) for seed in SEEDS]

    base = repeat(arm+'_P6')
    if study == 'A':
        tags = ['P', 'M', 'L']+(['M_old','L_old'] if repaired else [])
        return dict(P6=base, **{k: triple(arm+'_'+k) for k in tags})
    return dict(E0_R0=base, E1_R0=repeat('E1_R0_'+arm), S_R0=repeat('S_R0_'+arm),
                **{k: triple(k+'_'+arm) for k in ['E0_R1', 'E1_R1', 'S_R1']})


PAIR = dict(A=[('M', 'P'), ('L', 'P6'), ('P', 'P6')],
            B=[('E1_R0', 'E0_R0'), ('E1_R0', 'S_R0'), ('S_R0', 'E0_R0'),
               ('E0_R1', 'E0_R0'), ('E1_R1', 'E0_R1'), ('E1_R1', 'S_R1'),
               ('E1_R1', 'E0_R0'), ('S_R1', 'E0_R1'), ('E1_R1', 'E1_R0')])


def summary(point, draws):
    names = ['fixed', 'recalibrated', 'equal', 'fpr', 'recalibrated_fpr']
    def row(x, y):
        bounds = np.quantile(y, [.025, .975], axis=-1)
        return {k: [float(x[i]), *bounds[:, i].tolist()] for i, k in enumerate(names)}
    return dict(clean=row(point[0], draws[0]), crf32=row(point[1], draws[1]),
                shift=row(point[1]-point[0], draws[1]-draws[0]))


def transitions(panel, new, old):
    # Shape: seed, view, ID. Averaging decisions is used for counts only.
    result = {}
    for j, v in enumerate(VIEWS):
        result[v] = dict(added=np.mean([panel.counts(a & ~b) for a,b in zip(new[:, j], old[:, j])], 0).tolist(),
                         lost=np.mean([panel.counts(b & ~a) for a,b in zip(new[:, j], old[:, j])], 0).tolist())
    return result


def study(panel, table, points, calls, line, rng, n, sizes):
    resampler = Draws(panel, rng, n)
    bootstrap = {}
    out = dict(rng=rng, draws=n, contrasts={}, endpoints={})
    effects = {}
    for arm in ['D', 'F']:
        repaired = line=='A' and 'D_M_old_17' in table
        keys = recipe(line, arm, repaired)
        av, bs, hit, src, low = {}, {}, {}, {}, {}
        for tag, rows in keys.items():
            for key in dict.fromkeys(rows):
                if key not in bootstrap:
                    bootstrap[key] = resampler.resample(*table[key])
                    print(line, key, 'paired', flush=True)
            bs[tag] = np.einsum('si,svmi->vmi', resampler.seed, np.array([bootstrap[k] for k in rows]))
            hit[tag] = np.array([calls[k] for k in rows])
            stats = [[points[k][v] for v in VIEWS] for k in rows]
            av[tag] = np.array([[[q[m] for m in ('recall','recall','equal','fpr','fpr')] for q in t]
                                for t in stats])
            src[tag] = np.mean([[q['hits'] for q in t] for t in stats], 0)/sizes
            low[tag] = np.mean([[q['low'] for q in t] for t in stats], 0)
            out['endpoints'][arm+'_'+tag] = dict(keys=rows, low=low[tag].tolist(), source=src[tag].tolist(),
                auc=np.mean([[q['auc'] for q in t] for t in stats], 0).tolist(),
                mean=av[tag].mean(0)[:, [0,2,3]].tolist())
        for new, old in PAIR[line]+([('M','M_old'),('L','L_old')] if repaired else []):
            name = new+'-'+old
            x = av[new]-av[old]
            z = bs[new]-bs[old]
            ds = src[new]-src[old]
            leave = (ds.sum(1, keepdims=True)-ds)/8
            p = x.mean(0)
            require(np.allclose(ds.mean(1), p[:,0]), 'source weights')
            effects[arm, name] = (p, z)
            report = summary(p,z)
            report.update(paired_counts=transitions(panel, hit[new], hit[old]),
                          seed_recall=x[:,:,0].tolist(), positive=(ds>1e-12).sum(1).tolist(),
                          source=ds.tolist(), leave_one_min=leave.min(1).tolist(),
                          low=(low[new]-low[old]).tolist())
            report['checks'] = dict(clean=bool(p[0,0]>=-.01), crf=bool(p[1,0]>=.02),
                    both_bounds=bool(min(report['crf32'][q][1] for q in ['fixed','recalibrated'])>0),
                    equal=bool(p[1,2]>0), sources=bool(report['positive'][1]>=5 and leave.min(1)[1]>0),
                    fpr=bool(av[new].mean(0)[:,3].max()<=.055+1e-12 and p[:,3].max()<=.005+1e-12),
                    low=bool(low[new][0]<=low[old][0]+1e-12),
                    seeds=None if len(set(keys[new]+keys[old]))==2 else bool((x[:,1,0]>0).sum()>=2))
            out['contrasts'][arm+'_'+name] = report
        if line == 'B':
            x, y = effects[arm, 'E1_R1-E0_R1'], effects[arm, 'E1_R0-E0_R0']
            effects[arm, 'input_x_readout'] = x[0]-y[0], x[1]-y[1]
            out['contrasts'][arm+'_input_x_readout'] = summary(*effects[arm, 'input_x_readout'])
    for (arm, name), (p, z) in effects.items():
        if arm == 'D':
            q, b = effects['F', name]
            out['contrasts']['DminusF_'+name] = summary(p-q, z-b)
    return out


def main(root, manifest, dst):
    panel = Panel(root)
    table = {}
    for folder, row in json.loads(manifest.read_bytes()).items():
        path = root/'snn_bottleneck_20261227_v1/control'/folder
        if (path/'scores.npz').exists():
            part = load(path, panel, row['sha'])
            require(not table.keys() & part.keys(), 'unique endpoint')
            table.update(part)
    require(len(table)==42, 'endpoint count')
    if 'coverage1/mix2' in json.loads(manifest.read_bytes()):
        a = root/'snn_bottleneck_20261227_v1/control/coverage1'
        old = json.loads((a/'mix2/receipt.json').read_bytes())['old']
        for k, item in load(a/'mix1',panel,old).items():
            prefix,seed = k.rsplit('_',1)
            table[prefix+'_old_'+seed] = item
        require(len(table)==54,'legacy contrasts')
    pts, hit = {}, {}
    for k, (cal, dev) in table.items():
        pts[k], hit[k] = point(panel, cal, dev)
    joint = ~(hit['D_P6'] | hit['F_P6']).any(0)
    require(panel.counts(joint)==[2462,1848], 'anchor overlap')
    for k, h in hit.items():
        pts[k]['joint_both'] = panel.counts(h.all(0) & joint)
        pts[k]['joint_crf'] = panel.counts(h[1] & joint)
        pts[k]['clean_only'] = panel.counts(h[0] & ~h[1])
        pts[k]['crf_only'] = panel.counts(h[1] & ~h[0])
    sizes = np.array([int(np.sum(panel.group==g)) for g in SOURCES])
    result = dict(sources=SOURCES, n=sizes.tolist(), seeds=SEEDS, points=pts,
                  manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for line, rng in [('A', 2026122702), ('B', 2026122701)]:
        result[line] = study(panel, table, pts, hit, line, rng, 4000, sizes)
    with dst.open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    print('complete', hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
