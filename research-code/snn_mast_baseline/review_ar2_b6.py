"""Read-only CPU audit of A-R2 and B6. Run with python -B on the experiment host.

Use the adjacent, earlier controller audit for split isolation and generic checks.
No primary analysis modules or model inference are needed. Only aggregates leave the host.
"""
import json
import hashlib
from review_ar1_b5 import (AB, B4, ROOT, DRAWS, SEEDS, ROLES, Check, panels,
                           digest, read, np, torch)

A = AB / 'mech_a/ar2_transfer_codec_v1'
B = AB / 'opt_b/b6_frozen_transfer_probe_v1'
ARMS = ('i1d1', 'i1d0')
VIEWS = ('original', 'crf23', 'crf32')
A_SHA = '3a995b14eaad02d5ace71cfeba91e4043b681b01227315b83082d092e5a52808'
B_SHA = 'e2971440f1216fbcc3e17960e47296ac254cae41bf6e018265912f9500ec958f'
WEIGHTS = '370db2221ff78274cabc94f86386496dc1d4487a6cec5d40266728be6ea471b9'


def sources():
    a, b = read(A/'results.json', A_SHA), read(B/'analysis.json', B_SHA)
    am = read(A/'inputs.json', a['inputs_sha256'])
    bm = read(B/'inputs.json', b['input_sha256'])
    b6 = read(B/'evidence/B6_RECEIPT.json', '1bfa0bb9469a2b829db8c873713cf623a0f053cd7c9c052a102e6804eaf6235b')
    old = B/'superseded-transition-v1'
    v1 = read(old/'evidence/B6_RECEIPT.json', '9ab5110d702d845c7dad440f8351c57e44f563efb352f2cf1d604b96f6e40a13')
    for folder, receipt in [(old, v1), (B, b6)]:
        for name, sha in receipt['exports'].items():
            # Only the changed transition CSV was copied into the superseded folder.
            if folder == B or name == 'B6_TRANSITIONS.csv':
                assert digest(folder/'evidence'/name) == sha
    first = read(old/'analysis.json', v1['cloud_sha256']['analysis.json'])
    for n in ('989', '993'):
        assert first['panels'][n]['operating_points'] == b['panels'][n]['operating_points']
    assert v1['exports']['B6_OPERATING_POINTS.csv'] == b6['exports']['B6_OPERATING_POINTS.csv']
    assert v1['exports']['B6_TRANSITIONS.csv'] != b6['exports']['B6_TRANSITIONS.csv']
    assert a['draws'] == b['draws'] == DRAWS and a['seeds'] == SEEDS
    assert bm['weight_sha256'] == am['ordered_weights_sha256'] == WEIGHTS
    assert tuple(am['views']) == VIEWS and read(B/'queue-exit.json')['exit_code'] == 0
    dev, cal, layouts = panels()
    assert am['dev'] == bm['dev'] == dev.tolist() and am['cal'] == bm['cal'] == cal
    for n, groups in layouts.items():
        order = np.array(bm['layouts'][n])
        assert np.array_equal(dev[am['layout'][n]], order)
        assert set(map(tuple, groups.T)) == set(map(tuple, order.T))
    return a, b, am, bm, b6, dev, cal


def load(am, bm, b6, dev, cal):
    file = ROOT/'runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
    rows = torch.load(file, map_location='cpu', weights_only=True, mmap=True)['rows']
    book = read(B4/'export-5b63131/evidence/B4_RECEIPT.json', bm['b4_archive_sha256'])
    weights, out, error = [], {}, 0.
    for seed in SEEDS:
        for k, src in enumerate('HW', 1):
            fit_ids = [i for i, r in enumerate(rows) if r['split'] == 'train'
                       and r['archive_role'] in ('real', ROLES[k])]
            y = np.array([rows[i]['label'] for i in fit_ids])
            assert len(fit_ids) == 798 and y.sum() == 399
            for arm in ARMS:
                name = f'{seed}-{src}-{arm}-D'
                old = B4/'models'/name/'scores.npz'
                base = book['models'][name]
                af = A/'models'/f'{name}.npz'
                ar = read(af.with_suffix('.json'))
                path = B/'models'/name
                br, meta = b6['models'][name], bm['models'][name]
                assert ar['cell'] == name and ar['views'] == list(VIEWS)
                assert ar['artifact_sha256'] == digest(af) and ar['paired_sha256'] == am['paired_sha256']
                assert digest(old) == base['scores_sha256'] == ar['b4_scores_sha256'] == meta['scores_sha256']
                assert base['checkpoint_sha256'] == ar['weight_sha256'] == meta['checkpoint_sha256']
                weights.append(base['checkpoint_sha256'])
                assert meta['train'] == fit_ids and meta['labels'] == y.tolist()
                assert br['train_sha256'] == hashlib.sha256(np.array(fit_ids, dtype='<i8').tobytes()).hexdigest()
                assert all(x['flips'] == [0, 0] and x['max_abs_delta'] <= 1e-5 for x in ar['replay'].values())
                artifacts = {}
                for kind in ('scores', 'fit', 'train', 'heldout'):
                    f = path/f'{kind}.npz'
                    seal = read(f.with_suffix('.json'))
                    assert seal['data_sha256'] == digest(f) and seal['cell'] == name
                    if kind in ('fit', 'scores'):
                        assert seal['data_sha256'] == br[kind+'_sha256']
                    with np.load(f, allow_pickle=False) as z:
                        artifacts[kind] = dict(z)
                b, fit, train, held = artifacts.values()
                assert train['indices'].tolist() == fit_ids
                with np.load(af, allow_pickle=False) as a, np.load(old, allow_pickle=False) as o:
                    for data in [a, b, o, held]:
                        assert np.array_equal(data['dev_indices'], dev) and np.array_equal(data['cal_indices'], cal)
                    assert np.array_equal(a['calibration'], o['calibration']) and np.array_equal(b['O_cal'], o['calibration'])
                    assert np.array_equal(a['scores'][0], o['original']) and np.array_equal(b['O_dev'], o['original'])
                    for view, score in zip(VIEWS, a['scores'], strict=True):
                        assert np.isfinite(score).all()
                        out.setdefault((arm, src, view), []).append((score, a['calibration']))
                for h in 'OPZ':
                    cal_h = b[h+'_cal']
                    for rank, level in [(21, '0.05'), (5, '0.01')]:
                        assert br['cutoffs'][h][level] == np.sort(cal_h)[-rank]
                    if h == 'O':
                        continue
                    # Check the saved linear fit against the 798 training rows, without refitting.
                    x = train[h].astype(float)
                    mu, sd = x.mean(0), x.std(0)
                    assert fit[h+'_keep'].all() and (sd > 1e-12).all()
                    assert np.allclose(mu, fit[h+'_mean'], atol=1e-12, rtol=0)
                    assert np.allclose(sd, fit[h+'_scale'], atol=1e-12, rtol=0)
                    intercept, *coef = fit[h+'_coefficients']
                    w = np.array(coef)
                    z = (x-mu)/sd
                    residual = 1/(1+np.exp(-(z @ w + intercept))) - y
                    grad = np.r_[residual.mean(), z.T @ residual/798 + 0.01*w]
                    assert np.abs(grad).max() < 1.01e-9
                    for split in ('cal', 'dev'):
                        col = h+'_'+split
                        assert np.array_equal(held[split+'_indices'], b[split+'_indices'])
                        recomputed = (held[col].astype(float)-mu)/sd @ w + intercept
                        delta = np.abs(recomputed - b[col]).max()
                        assert delta < 1e-10
                        error = max(error, float(delta))
                    out.setdefault((arm, src, h), []).append((b[h+'_dev'], cal_h))
    assert hashlib.sha256(''.join(weights).encode()).hexdigest() == WEIGHTS
    return {k:(np.stack(v), np.stack(c)) for k, pairs in out.items() for v,c in [zip(*pairs)]}, error


def stream(rng, n):
    w, c, s = [rng.multinomial(m, np.full(m, 1/m), size=DRAWS) for m in (n, 400, len(SEEDS))]
    return w/n, c, s/len(SEEDS)


def interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def estimate(mask, weights, ref=None, check=None):
    w, _, s = weights
    seeds = mask.mean(1)
    draws = ((w @ mask.T) * s).sum(1)
    ci = interval(draws)
    if ref is not None:
        check(seeds.mean(), ref['point'])
        check(seeds, ref.get('per_seed', ref.get('by_seed')))
        check((seeds.sum()-seeds)/13, ref.get('leave_one_out', ref.get('leave_one_seed_out')))
        check(ci, ref['ci95'])
    return [float(seeds.mean()), *ci]


def audit_a(hits, ref, weights, check, mode, counts):
    effects = {}
    report = {}
    for arm in ARMS:
        for src in 'HW':
            for view in VIEWS:
                values = hits[arm, src, view]
                for j, role in enumerate(ROLES):
                    base = f'{src}/{arm}/{mode}/{view}/{role}'
                    estimate(values[:, j], weights, ref['absolute'][base], check)
                    if view == 'original':
                        continue
                    clean = hits[arm, src, 'original'][:, j] == bool(j)
                    after = values[:, j] == bool(j)
                    transitions = dict(new_error=clean & ~after, corrected=~clean & after,
                                       persistent_error=~clean & ~after, persistent_correct=clean & after)
                    for key, event in transitions.items():
                        row = ref['absolute'][base+'/'+key]
                        check(event.mean(1), row['by_seed'])
                        check(event.mean(), row['point'])
                    if view == 'crf32' and mode == 'fixed0.05' and arm == 'i1d1':
                        counts[src+'/'+role] = {key:int(x.sum()) for key, x in transitions.items()}
        for view in VIEWS[1:]:
            for j, t in enumerate('HW', 1):
                other = 'WH'[j-1]
                a, b = (hits[arm, s, 'original'][:, j].astype(float) for s in (t, other))
                x, y = (hits[arm, s, view][:, j].astype(float) for s in (t, other))
                loss = (b-y)-(a-x)
                assert np.array_equal(loss, (x-y)-(a-b))
                effects[view, arm, t] = dict(L_seen=a-x, L_held=b-y, J=loss, clean_gap=a-b,
                    encoded_gap=x-y, seen_encoded=x, held_encoded=y,
                    FPR_increase=hits[arm, t, view][:, 0].astype(float)-hits[arm, t, 'original'][:, 0])
            effects[view, arm, 'macro'] = {k:(v+effects[view, arm, 'W'][k])/2
                for k, v in effects[view, arm, 'H'].items() if k != 'FPR_increase'}
    for (view, arm, t), fields in list(effects.items()):
        if arm == 'i1d1':
            effects[view, 'snn_minus_continuous', t] = {k:v-effects[view, 'i1d0', t][k] for k,v in fields.items()}
    for key, fields in effects.items():
        prefix = '/'.join(key)
        for metric, mask in fields.items():
            row = ref['interactions'][f'{mode}/{prefix}/{metric}']
            stats = estimate(mask, weights, row, check)
            if (mode == 'fixed0.05' and key[0] == 'crf32') or (key[1:] == ('i1d1', 'macro') and metric in ('J','L_held')):
                report.setdefault(prefix, {})[metric] = stats
    return report


def audit_b(hits, ref, weights, check, alpha, counts):
    effects = {}
    out = {}
    for j, src in enumerate('HW', 1):
        target = 'WH'[j-1]
        for arm in ARMS:
            old, p, z = [hits[arm, src, v] for v in ('original','P','Z')]
            for head, arr in [('O',old), ('P',p), ('Z',z)]:
                effects[arm, src, head] = arr[:, [0, j, 3-j]].astype(float)
            o, new = old[:, 3-j], p[:, 3-j]
            shared = ~o & ~hits[ARMS[1-ARMS.index(arm)], src, 'original'][:, 3-j]
            same_source = old[:, j]
            same_target = hits[arm, target, 'original'][:, 3-j]
            lost = ~o & same_source
            neither = ~o & ~same_source
            events = dict(lost=lost, neither=neither, lost_recovered=lost & new,
                neither_recovered=neither & new, recovered=~o & new, new_miss=o & ~new,
                shared_missed=shared, shared_recovered=shared & new)
            name = f'{src}->{target}/{arm}/{alpha}'
            tab = ref['transitions'][name]
            assert tab['denominator'] == o.size
            for label, mask in events.items():
                check(mask.sum(), tab[label]['count'])
                estimate(mask, weights, tab[label], check)
            assert (new.sum()-o.sum()) == (events['recovered'].sum()-events['new_miss'].sum())
            if alpha == '0.05':
                entry = {k:int(v.sum()) for k,v in events.items()}
                # Descriptive decomposition following B5: fix target clip and vary training source.
                entry['same_target_seen_hit_then_held_miss'] = int((same_target & ~o).sum())
                entry['same_target_recovered'] = int((same_target & ~o & new).sum())
                entry['same_target_other_recovered'] = int((~same_target & ~o & new).sum())
                entry['same_target_seen_hit_new_miss'] = int((same_target & o & ~new).sum())
                counts[name] = entry
    for arm in ARMS:
        for head in 'OPZ':
            effects[arm,'macro',head] = (effects[arm,'H',head]+effects[arm,'W',head])/2
        for src in ('H','W','macro'):
            for first, second in [('P','O'),('Z','O'),('P','Z')]:
                effects[arm,src,first+'-'+second] = effects[arm,src,first]-effects[arm,src,second]
    for src in ('H','W','macro'):
        effects['arm_difference',src,'P-O'] = effects['i1d1',src,'P-O']-effects['i1d0',src,'P-O']
    for key, mask in effects.items():
        prefix = '/'.join(key)
        for idx, label in enumerate(('fpr','seen','held')):
            row = ref['operating_points'][prefix][alpha+'/fixed/'+label]
            stat = estimate(mask[:,idx], weights, row, check)
            if (alpha == '0.05' and (key[1] == 'macro' or key[2] == 'P-O')) or key == ('i1d1','macro','P-O'):
                out.setdefault(prefix, {})[label] = stat
    return out


def working_points(scores, pos, weights, specs):
    """Rebuild calibration and ROC sensitivities, with entire tie groups at the cutoff."""
    w, c, s = weights
    n = pos.shape[1]
    ancestors = np.vstack([np.ones(n), np.rint(w*n)]).astype(np.int16)
    calibration = np.vstack([np.ones(400), c]).astype(np.int16)
    results = {}
    for key in specs:
        src = key[1]
        series = []
        for vals, cal in zip(*scores[key]):
            real, positive = vals[pos[0]], vals[pos[2 if src == 'H' else 1]]
            # Locate the 21st highest calibration score and the 5% real-mass cutoff.
            thresholds = []
            for data, wt, target in ((cal,calibration,21), (real,ancestors,n*.05)):
                idx = np.argsort(-data, kind='stable')
                # Grow the prefix if a draw assigns too little mass to the top tail.
                width = 100
                while True:
                    cum = np.cumsum(wt[:,idx[:width]], axis=1, dtype=np.int32)
                    if np.min(cum[:,-1]) >= target:
                        break
                    assert width < len(idx)
                    width = min(2*width, len(idx))
                chosen = np.argmax(cum >= target, axis=1)
                thresholds.append(data[idx[chosen]])
            cut, matched = thresholds
            def above_and_tied(data, threshold):
                idx = np.argsort(-data, kind='stable')
                ordered = -data[idx]
                left = np.searchsorted(ordered,-threshold,'left')
                right = np.searchsorted(ordered,-threshold,'right')
                cdf = np.zeros((len(w)+1, int(right.max())+1), dtype=np.int32)
                np.cumsum(ancestors[:,idx[:right.max()]],axis=1,dtype=np.int32,out=cdf[:,1:])
                rows = np.arange(len(cdf))
                return cdf[rows,left], cdf[rows,right]-cdf[rows,left]
            over, ties = above_and_tied(real, matched)
            fraction = (n*.05-over)/ties
            assert 0 <= fraction.min() <= fraction.max() <= 1
            fake, equal = above_and_tied(positive, matched)
            tpr = (fake+fraction*equal)/n
            recal = above_and_tied(positive, cut)[0]/n
            fpr = above_and_tied(real, cut)[0]/n
            series.append(np.stack([tpr, recal, fpr]))
        results[key] = np.stack(series)
    return results


def check_draws(raw, weights, reference, check):
    point = raw[:,0]
    samples = (raw[:,1:].T * weights[2]).sum(1)
    ci = interval(samples)
    check(point, reference.get('by_seed', reference.get('per_seed')))
    check(point.mean(), reference['point'])
    check(ci, reference['ci95'])
    return [float(point.mean()), *ci]


def sensitivity(scores, pos, wa, wb, a, b, ac, bc):
    result = {}
    for line, weights, tags in [('A',wa,('original','crf32')), ('B',wb,('original','P','Z'))]:
        table = working_points(scores, pos, weights, [(arm,src,tag) for arm in ARMS
                                                     for src in 'HW' for tag in tags])
        def macro(arm, view, mode):
            return (table[arm,'H',view][:,mode]+table[arm,'W',view][:,mode])/2
        for mode, condition in enumerate(('equal5','recal0.05')):
            if line == 'A':
                effects = {}
                for arm in ARMS:
                    post = macro(arm,'crf32',mode)
                    effects[arm] = {'held_encoded':post, 'L_held':macro(arm,'original',mode)-post}
                    for src in 'HW':
                        diff = table[arm,src,'crf32'][:,2] - table[arm,src,'original'][:,2]
                        key = f'recal0.05/crf32/{arm}/{src}/FPR_increase'
                        if mode == 1:
                            result[key] = check_draws(diff,wa,a['interactions'][key],ac)
                effects['snn_minus_continuous'] = {k:v-effects['i1d0'][k] for k,v in effects['i1d1'].items()}
                for arm, entries in effects.items():
                    for metric, raw in entries.items():
                        key = f'{condition}/crf32/{arm}/macro/{metric}'
                        result[key] = check_draws(raw,wa,a['interactions'][key],ac)
            else:
                metric = ('matched5/held', '0.05/recalibrated/held')[mode]
                for arm in ARMS:
                    for control, report in [('original','O'), ('Z','Z')]:
                        delta = macro(arm,'P',mode)-macro(arm,control,mode)
                        group = f'{arm}/macro/P-{report}'
                        ref = b['operating_points'][group][metric]
                        result[group+'/'+metric] = check_draws(delta,wb,ref,bc)
    return result


def main():
    if not __debug__:
        raise ValueError('Run with assertions enabled')
    a, b, am, bm, b6, dev, cal = sources()
    scores, delta = load(am, bm, b6, dev, cal)
    report = dict(A=A.name, B=B.name, B4=B4.name, a_results_sha256=A_SHA, b_analysis_sha256=B_SHA,
        ordered_weight_sha256=WEIGHTS, paired_draws=DRAWS, seeds=SEEDS, heads_checked=112,
        max_reconstructed_logit_error=delta, matched_original_endpoints=56,
        b6_original_and_corrected_operating_points_identical=True,
        units='fractions or integer counts, arrays [point, lower95, upper95]', panels={})
    ra, rb = (np.random.default_rng(n) for n in (202612151,202612152))
    for n in ('989','993'):
        pos = np.array(am['layout'][n])
        ac, bc = Check(), Check()
        wa, wb = stream(ra, int(n)), stream(rb, int(n))
        entry = dict(A_transitions={}, B_transitions={})
        for alpha, rank in [('0.05',21),('0.01',5)]:
            hits = {k:v[:,pos] > np.sort(c,axis=1)[:,-rank,None,None] for k,(v,c) in scores.items()}
            entry['A_'+alpha] = audit_a(hits,a['panels'][n],wa,ac,'fixed'+alpha,entry['A_transitions'])
            entry['B_'+alpha] = audit_b(hits,b['panels'][n],wb,bc,alpha,entry['B_transitions'])
        entry['sensitivity'] = sensitivity(scores,pos,wa,wb,a['panels'][n],b['panels'][n],ac,bc)
        entry['checks'] = {'A':vars(ac), 'B':vars(bc)}
        report['panels'][n] = entry
    print(json.dumps(report, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
