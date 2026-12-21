"""Read-only controller audit of existing results; no parameter fitting or model selection.

Run in the cloud with Python -B and assertions. Output contains no per-video data.
The amplitude comparison is post hoc, conditional on these sources and trained models.
"""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np
import torch

torch.set_num_threads(1)
RUN = Path('/root/autodl-tmp/cvpr27/runs')
POOL = RUN / 'snn_ab_20261213_v1'
A = POOL / 'mech_a/ar4_gate_neighborhood_v1'
B = POOL / 'opt_b/b8_screen_replay_v1'
B4 = POOL / 'opt_b/b4_cross_render_v1'
B6 = POOL / 'opt_b/b6_frozen_transfer_probe_v1'
SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167]
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
SEALS = {}


def check(path, expected):
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, path.name


def read(path, expected):
    check(path, expected)
    SEALS[str(path.relative_to(RUN))] = expected
    return json.loads(path.read_bytes())


def train_views(rows, grid):
    info = read(B4 / 'views.json', 'dc58d085d8339ce9c277b6e96a12d0426c906e83678f446fa7659560870d4884')
    path = B4 / 'short.pt'
    check(path, info['sha256'])
    obj = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    index = {r['row']: r for r in info['rows'] if r['split'] == 'train'}
    assert sorted(index) == [i for i, r in enumerate(rows) if r['split'] == 'train']
    grouped, edges, changes, hashes = defaultdict(list), defaultdict(Counter), defaultdict(list), defaultdict(set)
    for i, v in index.items():
        r = rows[i]
        role = r['archive_role']
        assert (v['ancestor_id'], v['sample_id'], v['media_sha256'], v['label'], v['role']) == (
            r['ancestor_id'], r['sample_id'], r['expected_sha256'], r['label'], role)
        assert v['native_pts'] == r['dense_pts'] and len(set(v['native_pts'])) == 8
        assert v['original_rgb_sha256'] != v['short_rgb_sha256'] and obj['covered'][i]
        data = obj['residual'][i].numpy()
        assert hashlib.sha256(data.tobytes()).hexdigest() == v['feature_sha256']
        assert data.shape == (8, 7, 14, 14) and np.isfinite(data).all() and not np.array_equal(grid[i], data)
        grouped[r['ancestor_id']].append(role)
        edges[role][v['square_edge']] += 1
        changes[role].append(v['pixel_mae'])
        hashes[role].add(r['expected_sha256'])
    assert len(grouped) == 399 and all(sorted(g) == sorted(ROLES) for g in grouped.values())
    return dict(rows=len(index), ancestors=len(grouped), short_sha256=info['sha256'],
                square_edge=edges, pixel_mae_median={k:float(np.median(v)) for k,v in changes.items()},
                distinct_media={k:len(v) for k,v in hashes.items()})


def fold_links(rows):
    groups = defaultdict(set)
    for row in rows:
        if row['split'] == 'train':
            groups[row['expected_sha256']].add(row['ancestor_id'])
    links = [s for s in groups.values() if len(s) > 1]
    components = []
    for group in groups.values():
        linked = [block for block in components if block & group]
        components = [block for block in components if not block & group] + [group.union(*linked)]
    return dict(shared_media=len(links), affected_ancestors=len(set().union(*links)),
                exact_link_components=len(components), sizes=Counter(map(len, components)))


def screen(rows, inputs):
    base = B / 'full-screen-03/results'
    receipt = read(base / 'full-screen-receipt.json', 'e247e2651b3b2edeba2d4df1539c2b4c46db9980d547736d54e26d11e4c25ac8')
    archive = read(base / 'independent-receipt-verification-v3.json', '4e949500c1d138967421d5ce369c07f27b655b11318ae3e5ebea67d017115f34')
    replay = read(B / 'attempt-06/input-replay.json', '3c06e6b56aa63f654852b4c47cb2a6ca7576c1ebddf12228549f6d719b940de5')
    assert replay['cuda_feature_max_abs'] == 0 and not replay['input_replay_pass']
    ids = {r['sample_id']: i for i, r in enumerate(rows)}
    panel = {k: set(np.ravel(v)) for k, v in inputs['layouts'].items()}
    def split(i):
        if rows[i]['split'] != 'development_test':
            return rows[i]['split']
        if i in panel['989']:
            return 'dev989'
        return 'dev993_only' if i in panel['993'] else 'dev_outside_panels'
    path = base / 'candidate-pairs.jsonl'
    check(path, archive['candidate_pairs_sha256'])
    groups, old, unavailable, positive = Counter(), Counter(), Counter(), 0
    n3, current, cluster = defaultdict(set), defaultdict(set), defaultdict(set)
    skipped, queued, missing = set(), set(), set()
    new_ids = set()
    with path.open() as src:
        for count, x in enumerate(map(json.loads, src), 1):
            i = ids[x['current_id']]
            assert x['split'] == rows[i]['split']
            s = split(i)
            positive += int(x['strict_multitime_detected'])
            if not x['strict_multitime_evaluable']:
                unavailable[s] += 1
                missing.add(i)
            if 'first_window_hash' in x['routes']:
                groups[s] += 1
                if x['legacy_candidate']:
                    old[s] += 1
                    skipped.add(i)
                else:
                    queued.add(i)
                    text = f"B8-full-blind-v1|{x['query_id']}|{x['current_id']}"
                    new_ids.add(hashlib.sha256(text.encode()).hexdigest())
                n3[s].add(x['query_id'])
                current[s].add(i)
                cluster[s].add(rows[i]['ancestor_id'])
    assert count == receipt['candidate_union_pairs'] == 978338 and positive == 0
    assert sum(groups.values()) == 359 and len(new_ids) == 347
    public = base / 'full-blind-review'
    with (public / 'blind-review.csv').open() as src:
        assert new_ids == {r['pair_id'] for r in csv.DictReader(src)}
    return dict(union=count, strict_detected=positive, unavailable=unavailable,
                unavailable_current_rows=len(missing), old_only_current_rows=len(skipped-queued),
                old_current_rows=len(skipped), old_target_groups=len({rows[i]['ancestor_id'] for i in skipped}),
                first_window_pairs=groups, in_old_queue_excluded_from_sheets=old, new_sheets=groups-old,
                distinct_query={k:len(v) for k,v in n3.items()}, distinct_target={k:len(v) for k,v in current.items()},
                distinct_target_ancestors={k:len(v) for k,v in cluster.items()},
                cuda_max_abs=replay['cuda_feature_max_abs'], cpu_max_abs=replay['cpu_pixel_max_abs_by_pool'],
                b4_rgb_matches=replay['rgb_identity']['B4']['rows_matching_prepared_rgb_sha256'])


def stat_scores(grid, selected, head):
    # Separately reconstruct spatial moments and the across-time reduction.
    chunks = []
    for ids in np.array_split(selected, 64):
        x = grid[ids,2:].astype('float64').reshape(len(ids),6,7,196)
        mu = x.mean(-1)
        v = x - mu[...,None]
        sd = np.sqrt((v*v).mean(-1))
        norm = v / np.maximum(sd[...,None], 1e-8)
        cube = (norm*norm*norm).mean(-1)
        fourth = (norm*norm*norm*norm).mean(-1)
        m = np.stack([mu, sd, cube, fourth], axis=-2)
        chunks.append(np.stack([m.mean(1), m.std(1)], 1).reshape(len(ids), 56))
    return np.concatenate(chunks) @ np.array([head[k+'_amplitude']['coefficients'] for k in 'HW']).T


def neighbor(g):
    # Separable three by three sum; valid zero border, no wraparound.
    x = g.astype(float).reshape(-1,8,14,14)
    x = np.maximum(0, x-x.mean(axis=(-2,-1),keepdims=True))
    mass = x.sum((-2,-1),keepdims=True)
    q = np.divide(x, mass, out=np.zeros_like(x), where=mass>1e-12)
    p = q[:,:-1]
    h = p.copy()
    h[...,1:] += p[...,:-1]
    h[...,:-1] += p[...,1:]
    t = h.copy()
    t[...,1:,:] += h[...,:-1,:]
    t[...,:-1,:] += h[...,1:,:]
    return np.sum(t*q[:,1:],axis=(1,2,3))/7


def weights(rng, n):
    return rng.multinomial(n, np.full(n, 1/n), size=4000)


def paired(delta, aw, sw):
    # delta dimensions: direction, seed, ancestor. Preserve same-ancestor H/W triplets.
    x = np.concatenate([delta,delta.mean(axis=0,keepdims=True)])
    records = {}
    for key, v in zip(('H_to_W', 'W_to_H', 'macro'), x):
        samples = (aw @ v.T * sw).sum(1) / v.size
        records[key] = dict(mean=float(v.mean()), ci95=np.quantile(samples,[.025,.975]).tolist())
    return records


def load_scores(source, rows, stats):
    seal = read(A/'fit-seal.json','41e2a948390aeaab1d265e6034639b99ccb28492f39a6fe3a807a7644c03a0b1')
    assert seal['training_rows_only'] and seal['fit_count']==280
    scores = {}
    for arm in ['i1d1', 'i1d0']:
        for j, src in enumerate('HW'):
            for t, seed in enumerate(SEEDS):
                name = f'{seed}-{src}-{arm}-D'
                p = A/'cells'/f'{name}.npz'
                rec = json.loads(p.with_suffix('.json').read_bytes())
                fit = seal['training_fit'][name]['N']
                ref = source['models'][name]
                assert rec['artifact_sha256']==fit['input_artifact_sha256']
                assert rec['checkpoint_sha256']==ref['checkpoint_sha256']
                assert rec['logit_replay_max_abs_difference']==0 and rec['buffers_unchanged']
                check(p,rec['artifact_sha256'])
                q = B6/'models'/name/'heldout.npz'
                original = json.loads(q.with_suffix('.json').read_bytes())
                assert original['checkpoint_sha256']==ref['checkpoint_sha256']
                check(q, original['data_sha256'])
                with np.load(p,allow_pickle=False) as a, np.load(q,allow_pickle=False) as b:
                    assert a['train_indices'].tolist()==ref['train'] and a['train_labels'].tolist()==ref['labels']
                    assert set(ref['train'])=={i for i,r in enumerate(rows) if r['split']=='train' and r['archive_role'] in ('real', ROLES[j+1])}
                    for label, stage in [('calibration','cal'), ('dev','dev')]:
                        assert a[label+'_indices'].tolist()==b[stage+'_indices'].tolist()==source[stage]
                        base = b['O_'+stage].astype(float)
                        assert np.array_equal(base, a[label+'_o'])
                        n = neighbor(a[label+'_gates'])
                        key = arm,stage
                        if key not in scores:
                            scores[key]=np.empty((2,2,14,len(base)))
                        scores[key][0,j,t] = base
                        scores[key][1,j,t] = base + fit['beta']*((n-fit['mean'])/fit['std'])
    for stage, vals in stats.items():
        scores['stat',stage] = vals.T
    return scores


def on_panel(scores, source, panel):
    offset = {row:k for k,row in enumerate(source['dev'])}
    indices = np.array([[offset[i] for i in ids] for ids in source['layouts'][panel]])
    pos = np.stack((indices,indices[[0,2,1]]))
    methods = {}
    for arm in (['i1d1','i1d0','stat'] if panel=='989' else ['i1d1','i1d0']):
        for i, variant in enumerate(['O','N'] if arm!='stat' else ['amplitude']):
            cal = scores[arm,'cal'][i] if arm!='stat' else scores[arm,'cal'][:,None,:]
            dev = scores[arm,'dev'][i] if arm!='stat' else scores[arm,'dev'][:,None,:]
            test = np.stack([dev[j][:,pos[j]] for j in range(2)])
            methods[arm+'_'+variant] = (cal, test)
    return methods


def decisions(pair, rank=21):
    cal, test = pair
    return (test > np.sort(cal,axis=-1)[...,-rank,None,None]).astype(float)


def ar4(scores, source):
    gold = read(A/'analysis.json','2f3c8dfb615098f2a82183651a54a4a1b46a691e3275317d899088045602c89a')
    rng = np.random.default_rng(202612171)
    output = {}
    for panel in ['989','993']:
        methods = on_panel(scores,source,panel)
        aw = weights(rng,int(panel)).astype(float)
        weights(rng,400)  # Consume the same calibration draws as the registered fixed-cut analysis.
        sw = weights(rng,14)
        delta = {}
        for arm in ('i1d1','i1d0'):
            o,n = [decisions(methods[arm+'_'+label]) for label in 'ON']
            delta[arm] = (n-o)[:,:,2]
        delta['discrete_increment'] = delta['i1d1'] - delta['i1d0']
        ref = gold['panels'][panel]['summary']
        report = {}
        for k, d in delta.items():
            x = paired(d,aw,sw)
            for role, target in x.items():
                direction = 'macro' if role=='macro' else role[0]
                measure = 'cross' if k=='discrete_increment' and direction=='macro' else 'held'
                old = ref[f'{k}/N-O/{direction}/fixed5/{measure}']
                np.testing.assert_allclose([target['mean'],*target['ci95']], [old['point'],*old['ci95']],rtol=0,atol=1e-12)
            report[k]=x
        output[panel]=report
    return output


def inputs():
    source = read(B6/'inputs.json','33780669cb263df2de70530d04a52a1aef161420834562b03e3d46860e260c18')
    frozen = RUN/'r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
    check(frozen, 'bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7')
    cache = torch.load(frozen,weights_only=True,mmap=True,map_location='cpu')
    rows,grid = cache['rows'],cache['residual'].numpy()
    for layout in source['layouts'].values():
        for group in zip(*layout):
            assert len({rows[i]['ancestor_id'] for i in group})==1
            assert tuple(rows[i]['archive_role'] for i in group)==ROLES
            assert tuple(rows[i]['label'] for i in group)==(0,1,1)
            assert all(rows[i]['split']=='development_test' for i in group)
    assert len(source['cal'])==400 and all(rows[i]['split']=='calibration' and rows[i]['label']==0 for i in source['cal'])
    for k in ['ancestor_id','expected_sha256']:
        ids=[{rows[i][k] for i in group} for group in ([i for i,r in enumerate(rows) if r['split']=='train'],source['cal'],source['dev'])]
        assert len(set.union(*ids))==sum(map(len,ids))
    v = read(RUN/'transfer_event_lag_20261220_v1/input_result.json','34ca8efd89bdd44b7d07095614cb0af318f6bb9f9835c8752d8bb03702f011d7')
    idx = source['cal'] + list(np.ravel(source['layouts']['989']))
    data = stat_scores(grid, idx, v['heads'])
    positions = {i:j for j,i in enumerate(source['cal']+source['dev'])}
    values = np.full((len(positions),2),np.nan)
    values[[positions[i] for i in idx]]=data
    for j,src in enumerate('HW'):
        assert abs(np.sort(values[:400,j])[-21]-v['heads'][src+'_amplitude']['cutoff'])<1e-8
    scores=load_scores(source,rows,dict(cal=values[:400],dev=values[400:]))
    return source,rows,grid,scores,v


def equal_point(real, fake):
    # Include a fraction of the real-score boundary ties to hit exactly 5%.
    m = real.size*.05
    c = np.partition(real, -int(np.ceil(m)))[-int(np.ceil(m))]
    fraction = (m-(real>c).sum())/(real==c).sum()
    return float(((fake>c).sum() + fraction*(fake==c).sum())/fake.size)


def draws_for(cal, dev, aw, cw, sw):
    n = dev.shape[-1]
    budget = n*.05
    samples = np.empty((len(aw),len(cal),3))
    for i,(train, (real,_,fake)) in enumerate(zip(cal,dev)):
        ix = np.argsort(-real)
        calib = np.argsort(-train)
        for j in range(0, len(aw), 250):
            sl = slice(j,j+250)
            a = aw[sl]
            order = (a[:,ix].cumsum(1) < budget).sum(1)
            pivot = real[ix[order],None]
            above = ((real>pivot)*a).sum(1)
            tied = ((real==pivot)*a).sum(1)
            portion = (budget-above)/tied
            assert ((portion>=0)&(portion<=1)).all()
            samples[sl,i,0] = (((fake>pivot)*a).sum(1)+portion*((fake==pivot)*a).sum(1))/n
            k = (cw[sl][:,calib].cumsum(1)<21).sum(1)
            cutoff = train[calib[k],None]
            samples[sl,i,1] = ((fake>cutoff)*a).sum(1)/n
            samples[sl,i,2] = ((real>cutoff)*a).sum(1)/n
        # Verify weighted thresholds against explicit duplication, including the boundary ties.
        for k in (0, 1999, 3999):
            cut = np.sort(np.repeat(train, cw[k]))[-21]
            rr, ff = np.repeat(real, aw[k]), np.repeat(fake, aw[k])
            direct = [equal_point(rr,ff), (ff>cut).mean(), (rr>cut).mean()]
            np.testing.assert_allclose(direct, samples[k,i], rtol=0, atol=1e-12)
    return (samples*sw[...,None]).sum(1)/sw.shape[1]


def head_summary(pair):
    _,dev = pair
    f = decisions(pair).mean(axis=(1,3))
    eq = np.array([np.mean([equal_point(r,h) for r,s,h in group]) for group in dev])
    results = np.column_stack((f,eq))
    return {k:dict(zip(['fpr','seen','held','equal5_held'], row.tolist()))
            for k,row in zip(('H_to_W','W_to_H','macro'),[*results,results.mean(0)])}


def compare(scores,source,v):
    methods = on_panel(scores,source,'989')
    metrics = {name:head_summary(pair) for name,pair in methods.items()}
    old = read(RUN/'transfer_real_residual_20261220_v1/result.json','4818a4ec0035643e912959ea39d68b1a1c8932391c0ae681933b2f800aafe3b5')
    audit = read(RUN/'transfer_amplitude_audit_20261220_v1/audit.json','cb5ddf626ebc9c529f65a409e9c0aaaac91800c541a7b548d13d69227eaf2cfb')
    base = methods['i1d1_O']
    stat = methods['stat_amplitude']
    diff = decisions(stat)-decisions(base)
    for j,src in enumerate('HW'):
        k = ['H_to_W','W_to_H'][j]
        target = v['metrics'][src]['original']['amplitude']
        for measure, u in metrics['stat_amplitude'][k].items():
            assert abs(u-target[measure.replace('equal5_held','equal5')])<1e-12
        for measure, u in metrics['i1d1_O'][k].items():
            assert abs(u-old['results']['i1d1/'+src]['original'][measure])<1e-12
        fpr, _, held = diff[j].transpose(1,0,2)
        for field,d in [('gained',held),('lost',-held),('added_fp',fpr),('removed_fp',-fpr)]:
            assert int((d>0).sum())==audit['outcomes'][src][field]
    rng = np.random.default_rng(20261221)
    aw,cw,sw = [weights(rng,n) for n in (989,400,14)]
    fixed = {k:paired(diff[:,:,i],aw.astype(float),sw) for i,k in enumerate(['fpr','seen','held'])}
    changes = []
    for j in (0,1):
        changes.append(draws_for(stat[0][j],stat[1][j],aw,cw,sw)-draws_for(base[0][j],base[1][j],aw,cw,sw))
    extra = {}
    for k,vv in zip(('H_to_W','W_to_H','macro'), [*changes,np.mean(changes,axis=0)]):
        extra[k]={name:np.quantile(vv[:,i],[.025,.975]).tolist()
                  for i,name in enumerate(['equal5_held','recal5_held','recal5_fpr'])}
    def effect(key):
        return metrics['stat_amplitude'][key]['equal5_held'] - metrics['i1d1_O'][key]['equal5_held']
    asym = dict(mean=effect('W_to_H')-effect('H_to_W'),
                ci95=np.quantile(changes[1][:,0]-changes[0][:,0],[.025,.975]).tolist())
    return dict(levels=metrics,stat_minus_snn_fixed=fixed,stat_minus_snn_extra_ci95=extra,
                equal5_effect_W_to_H_minus_H_to_W=asym,
                draws=4000, seed=20261221, units='fractions',
                scope='Exploratory and conditional on the trained models. One deterministic statistical head per direction. Resample shared development ancestors, calibration and paired seed blocks; recompute thresholds within each resample.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled')
    source,rows,grid,scores,v = inputs()
    result = dict(train_views=train_views(rows,grid),fold_links=fold_links(rows),screen=screen(rows,source),
                  ar4=ar4(scores,source),transfer=compare(scores,source,v),receipts=SEALS)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
