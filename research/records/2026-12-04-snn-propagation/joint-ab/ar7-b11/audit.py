"""Controller audit, CPU and stdout only. No branch program or additional forward pass."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch


ROOT = Path('/root/autodl-tmp/cvpr27')
RUN = ROOT / 'runs/snn_ab_20261213_v1'
A = RUN / 'mech_a/ar7_prefix_v1/f8d4f70d1e0be7bccd0e04389d7fa2a57ad5ac37'
B = RUN / 'opt_b/b11_control_dryrun_v1/7e62fcc72eca483bae18e39ca50a33903c3f2690'
D = RUN / 'opt_b/b4_cross_render_v1'
REF = A / 'code/research/records/2026-12-04-snn-propagation/joint-ab'
SEEDS, SOURCES, ARMS = (101, 103, 107), ('H', 'W'), ('i1d1', 'i1d0')
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
CELLS = list(product(SEEDS, SOURCES, ARMS))
METHODS = ('T0', 'N', 'Nlate', 'F')
RELEASE = '151cd322c7edc9abed5c95cf570160facaccfff6'


def verify(path, expected):
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, path
    return path


def load(path, expected=None):
    if expected:
        verify(path, expected)
    return json.loads(path.read_text())


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def archives():
    a = load(A/'export/receipt.json', '5126975594a96a33e4058711a98e96d9c02e51f5b0f7ce2ab4b8644c2e2f2221')
    b = load(B/'B11_RECEIPT.json', '5a458d2ba9236c9301fe0655220cd41e53d10eac6647e31146e23eb2e6cf8953')
    assert a['manifest']['release'] == b['release'] == RELEASE
    assert a['manifest']['commit'] == A.name and b['commit'] == B.name
    assert a['exit_code'] == b['exit_code'] == load(A/'exit.json')['exit_code'] == 0
    assert not a['training'] and not b['training'] and b['parameter_updates'] == 0
    assert all(int((B/(s+'.rc')).read_text()) == 0 for s in ('seal','replay','verify'))
    assert load(B/'assignments.seal', b['assignment_sha256'])['plans'] == b['plan_sha256']
    for section in ('signal', 'head', 'stats'):
        for name, obj in a[section]['exports'].items():
            verify(A/'export'/(name+'.csv'), obj['sha256'])
    for name, seal in b['export_sha256'].items():
        verify(B/name, seal)
    shared = load(REF/'ROUND_TRANSFER_20261215.json',
                  '74d18a156f5e6caa85e9dc4b0280a06169aab73a775c69c6d0b959524a8e98b1')['read_only']
    ref = load(REF/'ar5-b9/B4_D_REFERENCE.json',
               '07980546a8b8d686af03c25f118ca42e2b5f018bb72bdc82288cc37323b3f97e')['endpoints']
    views = load(D/'views.json', a['inputs']['input_hashes']['views_sha256'])['rows']
    rows = {r['row']: r for r in views}
    assert len(rows) == len(views) == 4576
    train, cal, dev = parts = [np.array(sorted(i for i, r in rows.items() if r['split'] == s))
                              for s in ('train', 'calibration', 'development_test')]
    assert [len(x) for x in parts] == [1197, 400, 2979]
    for k in ('ancestor_id','sample_id','media_sha256','original_rgb_sha256'):
        groups = [{rows[i][k] for i in p} for p in parts]
        assert len(set.union(*groups)) == sum(map(len, groups))
    assert all(r['label'] == int(r['role'] != 'real') for r in views)
    assert all(rows[i]['role'] == 'real' for i in cal)

    def layout(ids, n):
        lookup = {(rows[i]['ancestor_id'], rows[i]['role']): i for i in ids}
        order = sorted({a for a, _ in lookup})
        assert len(order) == n and len(lookup) == len(ids) == 3*n
        return np.array([[lookup[a, r] for a in order] for r in ROLES])

    index = np.r_[cal, dev]
    mapper = {i:j for j,i in enumerate(index)}
    panels = {}
    for n in (989, 993):
        item = shared['source_index'][str(n)]
        ids = np.load(verify(ROOT / shared['panel_path'] / item['file'], item['sha256']))
        panels[n] = np.vectorize(mapper.__getitem__)(layout(ids, n))
    assert set(panels[989].flat) < set(panels[993].flat) == set(range(400, len(index)))
    return a, b, ref, index, panels, layout(train, 399)


def readout(state):
    """Collapse the entire O head (EMA included) to 8 x 3 coefficients + offset."""
    w = {k: v.double().numpy() for k, v in state.items()
         if k.startswith(('auxiliary_head', 'anomaly_', 'gate_projection'))}
    a, g = np.split(w['auxiliary_head.weight'][0], 2)
    mix = np.exp(w['anomaly_weights'])
    ema = np.tril(.5 ** (1 + np.subtract.outer(np.arange(8), np.arange(8))))
    wa = np.outer(a @ w['anomaly_projection.weight'] @ ema, mix/mix.sum())
    wg = (g @ w['gate_projection.weight']).reshape(8, 3)
    bias = (w['auxiliary_head.bias'][0] + a @ w['anomaly_projection.bias']
            + g @ w['gate_projection.bias'])
    return wa, wg, bias


def operating(y, anchor, ids, src):
    real, seen, held = y[ids[[0, 1, 2] if src == 'H' else [0, 2, 1]]]
    data = np.array([real, seen, held])
    n = len(real)
    tr, fixed, decisions = {}, {}, {}
    for level, rank in (('0.05', 21), ('0.01', 5)):
        cut = np.partition(anchor[:400], -rank)[-rank]
        tr[level] = cut
        decisions[level] = data > cut
        for key, x in zip(('fpr', 'seen', 'held'), decisions[level]):
            fixed[level+'|fixed|'+key] = x.mean()
    # Independent empirical ROC: credit the fractional observation at each tied score.
    ordered = np.sort(real)
    for role, fake in [('seen', seen), ('held', held)]:
        lt = np.searchsorted(ordered, fake)
        le = np.searchsorted(ordered, fake, side='right')
        fixed['auroc|'+role] = (lt + le).mean()/(2*n)
        fixed['equal5|'+role] = np.clip((.05*n - (n-le))/np.maximum(le-lt, 1), 0, 1)[le>lt].sum()/n
        fixed['equal5|'+role] += ((le == lt) & (n-le < .05*n)).mean()
    return tr, fixed, decisions


def resampled(real, fake, anchor, w, cw):
    """Use weighted empirical CDFs for fixed, recalibrated and matched held recall."""
    n = len(real)
    def cdf(x, mass):
        order = np.argsort(x)
        cumulative = np.zeros((len(mass), len(x)+1), dtype=np.int16)
        np.cumsum(mass[:, order], axis=1, out=cumulative[:, 1:])
        return x[order], cumulative

    r, cr = cdf(real, w)
    f, cf = cdf(fake, w)
    c, cc = cdf(anchor, cw)
    j = np.arange(len(w))
    # First ascending index above the remaining negative mass.
    cut = r[(cr[:, 1:] <= .95*n).sum(1)]
    lo, hi = np.searchsorted(r, cut), np.searchsorted(r, cut, 'right')
    fraction = (cr[j, hi] - .95*n) / (cr[j, hi] - cr[j, lo])
    lower = cf[j, np.searchsorted(f, cut)]
    upper = cf[j, np.searchsorted(f, cut, 'right')]
    matched = (n - upper + fraction*(upper-lower))/n
    ccut = c[(cc[:, 1:] <= 379).sum(1)]
    return {'equal5|held': matched,
            '0.05|fixed|held': 1-cf[:, np.searchsorted(f, c[-21], 'right')]/n,
            '0.05|fixed|fpr': 1-cr[:, np.searchsorted(r, c[-21], 'right')]/n,
            '0.05|recalibrated|held': 1-cf[j, np.searchsorted(f, ccut, 'right')]/n}


def tail_average(real, fake):
    """Mean held recall over empirical 1%-5% FPR, linear within ties; descriptive only."""
    ordered = np.sort(real)
    n = len(real)
    start = 1 - np.searchsorted(ordered, fake, side='right')/n
    end = 1 - np.searchsorted(ordered, fake)/n
    def area(t):
        rise = np.clip(t-start, 0, end-start)
        return np.maximum(t-end, 0) + .5*rise**2/np.where(end == start, 1, end-start)
    return (area(.05)-area(.01)).mean()/.04


def range_test(base, x):
    extremes = [100*((x[:, :, 0] < .01).mean() - (base[:, :, 0] < .01).mean()),
                100*((x[:, :, 0] > .99).mean() - (base[:, :, 0] > .99).mean())]
    rms = lambda y: np.maximum(1e-6, np.sqrt(np.var(y, axis=0).mean(0)))
    rat = rms(x)/rms(base)
    return bool(max(map(abs, extremes)) <= 5 and min(rat) >= .75 and max(rat) <= 4/3)


def initial_state(state, arm, dose):
    """Algebra on trained biases: all seven grid maps are zero at t=0."""
    def w(k):
        return state[k].double().numpy()
    conv = w('channel_conv.bias').reshape(7,20)
    normalized = (conv-conv.mean(1,keepdims=True))/np.sqrt(conv.var(1,keepdims=True)+1e-5)
    x = normalized*w('channel_norm.weight').reshape(7,20)+w('channel_norm.bias').reshape(7,20)
    theta = np.exp(w('log_threshold')).clip(.05,10)[:,None]
    leak = (1-1/(2*np.exp(w('log_tau'))).clip(1,20))[:,None]
    z = x/theta
    fired = (np.floor(z+.5) if arm=='i1d1' else z).clip(0,4)/4
    assert (dose[:,0,0,2] == (fired>0).sum()*196).all()
    assert abs(dose[:,0,0,0]-fired.mean()).max() < 1e-5
    carry = leak*(z-fired)
    return dict(active=float((fired>0).mean()), amplitude=float(fired.mean()),
                abs_carry_in_thresholds=float(abs(carry).mean()),
                fraction_ge_half=float((abs(carry)>=.5).mean()),
                positive_ge_half=float((carry>=.5).mean()),negative_le_minus_half=float((carry<=-.5).mean()))


def a_replay(a, ref, index, panels):
    counts = dict(chunks=0, reconstructed=0, worst=0., endpoints=0, guards=0, initial={})
    targets = { (int(r['panel']),int(r['seed']),r['source'],r['arm'],r['method']): r
                for r in table(A/'export/endpoints.csv') }
    guards = {(int(r['seed']),r['source'],r['arm'],r['method'],r['group']):int(r['range_ok'])
              for r in table(A/'export/guards.csv')}
    scores, info = {}, {}
    for cell in CELLS:
        seed,src,arm = cell
        tag = '-'.join(map(str,cell))
        p = A/'models'/tag
        q = D/'models'/(tag+'-D')
        anchor = ref[tag+'-D']
        meta = load(p/'complete.json', a['models'][tag]['seal'])
        assert meta['commit'] == A.name and meta['unchanged'] and meta['tag'] == tag
        assert meta['conditions'] == list(METHODS)
        assert meta['checkpoint_sha256'] == anchor['checkpoint_sha256']
        state = torch.load(verify(q/'latest.pt', anchor['checkpoint_sha256']),
                           mmap=True, weights_only=True, map_location='cpu')['model']
        wa, wg, bias = readout(state)
        parts = []
        for item in meta['files']:
            with np.load(verify(p/item['name'],item['sha256'])) as z:
                parts.append((z['rows'],z['logits'],z['gates'],z['dose']))
        rows, y, gate, dose = [np.concatenate(seq) for seq in zip(*parts)]
        assert np.array_equal(rows, index)
        counts['initial'][tag] = initial_state(state,arm,dose)
        with np.load(verify(q/'scores.npz',anchor['scores_sha256'])) as z:
            assert np.array_equal(index, np.r_[z['cal_indices'], z['dev_indices']])
            assert np.array_equal(y[:,0], np.r_[z['calibration'],z['original']])
        gate = gate.astype(float)
        assert np.array_equal(gate[:,0,:3],gate[:,1,:3])
        assert np.array_equal(gate[:,0,:5],gate[:,2,:5])
        assert np.array_equal(gate[:,1,5:],gate[:,2,5:])
        assert np.array_equal(gate[:,0,:5],gate[:,3,:5])
        pieces = (gate*(wa+wg)).sum(-1)
        err = np.abs(pieces.sum(-1)+bias-y).max()
        assert err < 1e-5
        counts['chunks'] += len(parts)
        counts['reconstructed'] += y.size
        counts['worst'] = max(counts['worst'],float(err))
        for j,m in enumerate(METHODS):
            scores[cell,m] = y[:,j].astype(float)
            for n,ids in panels.items():
                r = targets[(n,*cell,m)]
                tr,metrics,_ = operating(y[:,j].astype(float),y[:,0].astype(float),ids,src)
                for k,v in {**metrics,'cut5':tr['0.05'],'cut1':tr['0.01']}.items():
                    assert abs(v-float(r[k])) < 1e-12, (cell,k,v,r[k])
                counts['endpoints'] += 1
        # Post hoc decomposition of the measured N - T0 logit difference.
        # Start from the archived T0 and add only the designated terms.
        delta = pieces[:,1]-pieces[:,0]
        for k,idx in [('only3',[3]),('except3',[4,5,6,7]),('only4',[4])]:
            scores[cell,k] = scores[cell,'T0']+delta[:,idx].sum(1)
        info[tag] = {}
        real, held = panels[989][[0, 2 if src == 'H' else 1]]
        for name,ix in [('cal',np.arange(400)),('989-real',real),('989-held',held)]:
            detail = {}
            for j,m in enumerate(METHODS[1:],1):
                sl = slice(3 if j==1 else 5,8)
                ok = range_test(gate[ix,0,sl],gate[ix,j,sl])
                assert ok == guards[(*cell,m,name)]
                assert (dose[ix,j,sl,1]>0).any(1).mean() >= .1
                detail[m] = ok
                counts['guards'] += 1
            detail['except3'] = range_test(gate[ix,0,4:],gate[ix,1,4:])
            detail['only3'] = range_test(gate[ix,0,3:4],gate[ix,1,3:4])
            detail['only4'] = range_test(gate[ix,0,4:5],gate[ix,1,4:5])
            assert (dose[ix,1,3:8,1]>0).all()
            info[tag][name] = detail
    assert counts['chunks'] == 336 and counts['endpoints'] == len(targets) == 96
    return scores,counts,info


def paired(scores, panels):
    """Recreate all primary interval families. Additional contrasts use the same paired draws."""
    rng = np.random.default_rng(5107103)
    def mass(k):
        x = rng.multinomial(k,np.full(k,1/k),size=4000)
        return np.vstack([np.ones(k,dtype=np.int16),x.astype(np.int16)])
    result = {}
    checked, error = 0, 0.
    for n, ids in panels.items():
        w, cw, sw = mass(n), mass(400), mass(3)
        draws = {}
        for (cell,m),y in scores.items():
            if n==993 and m not in METHODS:
                continue
            test = ids[2 if cell[1]=='H' else 1]
            draws[cell,m] = resampled(y[ids[0]], y[test], scores[cell,'T0'][:400],w,cw)
        def summarize(contrast,arm,source,metric):
            p,q = contrast.split('-')
            def delta(s,kind):
                group = SOURCES if source=='macro' else [source]
                return np.mean([draws[(s,src,kind),p][metric]-draws[(s,src,kind),q][metric]
                                for src in group],axis=0)
            raw = np.stack([delta(s,arm) if arm in ARMS else delta(s,ARMS[0])-delta(s,ARMS[1])
                            for s in SEEDS],axis=1)
            distribution = (raw*sw).mean(1)
            return np.r_[distribution[0],np.percentile(distribution[1:],[2.5,97.5]),
                         raw[0], (raw[0].sum()-raw[0])/2]
        for row in table(A/'export/contrasts.csv'):
            if int(row['panel']) != n or row['metric'] not in draws[CELLS[0],'T0']:
                continue
            calc = summarize(*(row[k] for k in ('contrast','arm','source','metric')))
            error = max(error, float(abs(calc-np.array(list(row.values())[5:14],float)).max()))
            checked += 1
        if n==989:
            for m,arm in product(('N','only3','except3','only4','Nlate'),ARMS+('excess',)):
                entry = {}
                for metric in draws[CELLS[0],'T0']:
                    points = summarize('T0-'+m,arm,'macro',metric)
                    sources = [summarize('T0-'+m,arm,source,metric)[0] for source in SOURCES]
                    entry[metric] = (100*np.r_[points,sources]).round(6).tolist()
                result[arm+':T0-'+m] = entry
    assert checked==288 and error < 1e-12,(checked,error)
    return dict(checked=checked,worst=error,columns='macro lo hi s101 s103 s107 omit101 omit103 omit107 H W',
                differences_pp=result)


def switches(scores,panels,info):
    results = {}
    for cell in CELLS:
        seed,src,arm = cell
        tag = '-'.join(map(str,cell))
        y = scores[cell,'T0']
        cut = np.sort(y[:400])[-21]
        real,held = panels[989][[0,2 if src=='H' else 1]]
        for m in ['N','only3','except3','only4','Nlate']:
            alt = scores[cell,m]
            row = {}
            for role,idx in [('real',real),('held',held)]:
                pos,other = y[idx]>cut,alt[idx]>cut
                row[role] = [int((pos&~other).sum()),int((other&~pos).sum())]
                row[role+'_shift'] = float((y[idx]-alt[idx]).mean())
            row['tail_pp'] = 100*(tail_average(y[real],y[held])-tail_average(alt[real],alt[held]))
            row['range_pass'] = sum(g[m] for g in info[tag].values())
            results[tag+':'+m] = row
    return results


def batches(seed, src, train):
    """Recreate B4's global row IDs, including the alternating 22/23 tail slots."""
    def rng(*args):
        blob = hashlib.sha256('|'.join(map(str,args)).encode()).digest()
        return torch.Generator().manual_seed(int.from_bytes(blob[:8],'little'))
    salt = 'b4-cross-render-v1'
    order = []
    for role in (0,1 if src=='H' else 2):
        gen = rng(salt,seed,ROLES[role],'order')
        perm = torch.cat([torch.randperm(399,generator=gen) for _ in range(49)]).numpy()
        order.append(train[role,perm])
    loc = rng(salt,seed,'slots')
    r = f = 0
    for t in range(1,613):
        nr = 32 if t%19 else 23-(t//19)%2
        nf = 32 if t%19 else 45-nr
        ids = np.r_[order[0][r:r+nr],order[1][f:f+nf]]
        mix = torch.randperm(nr+nf,generator=loc).numpy()
        reals = np.flatnonzero(mix<nr)
        rand = reals[torch.randperm(nr,generator=rng('b9-tail-v1',seed,src,t)).numpy()[:2]]
        yield ids[mix],reals,rand
        r,f = r+nr,f+nf
    assert r == f == 19280


def b_replay(b, train):
    """Bound the *static* ranking gradient at fixed archived counts, without inventing timestamps."""
    real = np.sort(train[0])
    cols = {(r['endpoint'],r['method']):r for r in table(B/'B11_REPLAY.csv')}
    out = {}
    worst = 0.
    def digest(x):
        return hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()

    def top(mass):
        return float(np.sort(mass)[-10:].sum()/mass.sum())

    for cell in CELLS:
        seed,src,arm = cell
        tag = '-'.join(map(str,cell))
        plan = load(B/('control-'+tag+'.json'),b['plan_sha256'][tag])
        replay = load(B/('replay-'+tag+'.json'),b['replay_sha256'][tag])
        assert replay['seal'] == b['assignment_sha256'] and replay['endpoint'] == tag
        assert plan['row_sha256'] == digest(real)
        assert plan['matched']['flow'] == 1224 and not plan['matched']['deficit']
        baseline = tag+'-D'
        train_file = RUN/'opt_b/b6_frozen_transfer_probe_v1/models'/baseline/'train.npz'
        with np.load(verify(train_file,b['inputs']['b6_train'][baseline])) as z:
            ids = z['indices']
            assert len(ids)==798 and set(ids)==set(train[[0,1 if src=='H' else 2]].flat)
            y = np.full(int(train.max()+1),np.nan)
            y[ids] = z['O'].reshape(-1)
            assert np.isfinite(y[ids]).all()
        h,m = (np.array(plan[k]) for k in ('hard','target'))
        assert h.sum()==m.sum()==1224
        for key in ('hard','random'):
            old = RUN/'opt_b/b9_tail_v2/models'/(tag+'-'+key)/'selection.json'
            sel = load(old,plan['selection_sha256'][key])
            assert [sel.get(str(i),0) for i in real] == plan[key]
        # Per-occurrence derivative wrt a real logit *if* that slot was selected.
        slopes = [[] for _ in real]
        bce,g = np.zeros((2,399))
        used = {method:np.zeros(399,dtype=int) for method in ('hard@D','M','random')}
        rank = {method:np.zeros(399) for method in used}
        tables = replay['result']['tables']
        for j,(batch,r,rand) in enumerate(batches(seed,src,train)):
            assert digest(batch) == plan['batch_sha256'][j]
            loc = np.searchsorted(real,batch[r])
            assert np.array_equal(real[loc],batch[r])
            yr, yf = y[batch[r]],np.delete(y[batch],r)
            slope = .125*(1/(1+np.exp(yf[None,:]-yr[:,None]))).mean(1)
            for idx,s in zip(loc,slope):
                slopes[idx].append(s)
            np.add.at(bce,loc,1/(1+np.exp(-yr))/len(batch))
            np.add.at(g,loc,.5*yr.clip(min=0)/len(r))
            selections = {'hard@D':r[np.argsort(-yr,kind='stable')[:2]],
                          'M':plan['matched']['slots'][j], 'random':rand}
            for kind,slots in selections.items():
                assert len(set(slots))==2 and set(slots)<=set(r)
                assert np.array_equal(slots,tables[kind][j])
                pos = np.searchsorted(r,slots)
                np.add.at(used[kind],loc[pos],1)
                np.add.at(rank[kind],loc[pos],slope[pos])
        assert np.array_equal(used['M'],m) and np.array_equal(used['random'],plan['random'])
        exposure = np.array(list(map(len,slopes)))
        assert sorted(exposure)==[48]*271+[49]*128
        for k in (48,49):
            sub = exposure==k
            assert sorted(h[sub])==sorted(m[sub])
        for kind in used:
            v = rank[kind]
            stats = dict(weighted_G_over_BCE=g.sum()/bce.sum(),weighted_rank_over_BCE=v.sum()/bce.sum(),
                         rank_grad_top10=top(v),G_grad_top10=top(g),G_unique=int((g>0).sum()),
                         G_mass_on_rank_rows=g[used[kind]>0].sum()/g.sum(),count_top10=top(used[kind]))
            worst = max(worst,max(abs(val-float(cols[tag,kind][k])) for k,val in stats.items()))
        # Relax the two-per-batch constraints: feasible schedules must lie inside these bounds.
        def limits(counts):
            low,high = 0.,0.
            for samples,k in zip(slopes,counts):
                v = np.sort(samples)
                assert 0<=k<=len(v)
                low += v[:k].sum()
                high += v[len(v)-k:].sum()
            return np.array([low,high])
        lh,lm = limits(h),limits(m)
        assert lm[0]-1e-10 <= rank['M'].sum() <= lm[1]+1e-10
        top40 = np.lexsort((real,-y[real]))[:40]
        out[tag] = dict(hard_B9_bounds_over_BCE=(lh/bce.sum()).tolist(),
                        M_bounds_over_BCE=(lm/bce.sum()).tolist(),
                        min_hard_to_M=float(lh[0]/lm[1]),max_hard_to_M=float(lh[1]/lm[0]),
                        hard_top40=float(h[top40].sum()/1224), M_top40=float(m[top40].sum()/1224),
                        G_over_BCE=float(g.sum()/bce.sum()), G_top10=top(g),
                        G_mass_on_hard_B9_ids=float(g[h>0].sum()/g.sum()),
                        G_mass_on_static_hard_ids=float(g[used['hard@D']>0].sum()/g.sum()),
                        static_hard_rank_over_BCE=float(rank['hard@D'].sum()/bce.sum()),
                        static_hard_rank_G_cos=float(g@rank['hard@D']/np.linalg.norm(g)/np.linalg.norm(rank['hard@D'])),
                        M_rank_over_BCE=float(rank['M'].sum()/bce.sum()),
                        top10_BCE=top(bce), top10_BCE_hard=top(bce+rank['hard@D']),
                        top10_BCE_hard_G=top(bce+rank['hard@D']+g),top10_BCE_M_G=top(bce+rank['M']+g))
    assert worst<1e-10
    return dict(models=len(out),steps=612*len(out),M_slots=1224*len(out),
                checked_summaries=7*len(cols),worst=float(worst),by_model=out)


if __name__ == '__main__':
    torch.set_num_threads(1)
    a,b,ref,index,panels,train = archives()
    scores,counts,info = a_replay(a,ref,index,panels)
    findings = dict(release=RELEASE, executions=[A.name,B.name],a_checks=counts,a=paired(scores,panels),
                    a_switches=switches(scores,panels,info),b=b_replay(b,train))
    print(json.dumps(findings,indent=2,allow_nan=False))
