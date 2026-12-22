"""Independent CPU replay from global IDs and per-clip scores. No ar6_stats imports or writes."""
import csv
import json
from itertools import product
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
from time import perf_counter
import numpy as np

from ar5_recheck import (ARMS, DIRS, METRICS, ROLES, SEEDS, TARGETS, Comparisons, check, concordance,
                          descending_rank, gate, hits, multiplicities)
from ar6_core import B4, OLD, R5, REFERENCE, RUN, SHARED, check_run, free, read, sealed, sha

MODES = ('T0','T2','T1','T1_restore','T1_head','T3','aligned','sham')
PAIRS = (('T0','T2'),('T0','T1_restore'),('T0','T3'),('T0','T1'),('T0','T1_head'),
         ('aligned','T0'),('aligned','sham'))


def metrics(cal, dev, w, cw):
    n = len(dev[0])
    values, decisions, cut = {}, {}, {}
    for alpha,rank in TARGETS:
        t = sorted(cal,reverse=True)[rank-1]
        cut[alpha] = float(t)
        bootstrap = descending_rank(cal,cw,rank)
        for name,x in zip(METRICS,dev,strict=True):
            d = x>t
            decisions[alpha,name] = d
            values[f'{alpha}|fixed|{name}'] = (w @ d.astype(np.int32))/n
            values[f'{alpha}|recalibrated|{name}'] = hits(x,w,bootstrap)/n
    real = dev[0]
    boundary = descending_rank(real,w,(n+19)//20)
    above = hits(real,w,boundary)
    tie = (w*(real==boundary[:,None])).sum(1)
    portion = (n/20-above)/tie
    check(np.all((portion>=0)&(portion<=1)),'equal-FPR boundary')
    for kind,x in zip(METRICS[1:],dev[1:],strict=True):
        values['equal5|'+kind] = (hits(x,w,boundary)+portion*(w*(x==boundary[:,None])).sum(1))/n
        values['auroc|'+kind] = concordance(real,x,w)
    values['auroc|macro'] = (values['auroc|seen']+values['auroc|held'])/2
    return values,decisions,cut


def indexed_table(receipt, name, keys):
    path = RUN/'export'/(name+'.csv')
    item = receipt['exports'][name]
    sha(path,item['sha256'])
    with path.open() as f:
        rows = {tuple(row[k] for k in keys.split()):row for row in csv.DictReader(f)}
    check(len(rows)==item['rows'],name+' duplicated key')
    return rows


def independent_inputs(checks):
    from pathlib import Path
    entries = sealed(B4/'views.json',R5['provenance']['views_sha256'])['rows']
    v = {e['row']:e for e in entries}
    check(len(entries)==len(v)==4576,'view index')
    for i,e in v.items():
        check(e['role'] in ROLES and e['label']==int(e['role']!='real'),'role-label')
    parts = [sorted(i for i,e in v.items() if e['split']==s) for s in ('train','calibration','development_test')]
    train,cal,dev = parts
    check(list(map(len,parts))==[1197,400,2979] and all(v[i]['role']=='real' for i in cal),'splits')
    for key in ('ancestor_id','sample_id','media_sha256','original_rgb_sha256'):
        groups = [{v[i][key] for i in part} for part in parts]
        check(sum(map(len,groups))==len(set.union(*groups)),'cross split '+key)
    panels = {}
    for n in (989,993):
        spec = SHARED['source_index'][str(n)]
        path = Path(SHARED['panel_path'])/spec['file']
        sha(path,spec['sha256'])
        ids = np.load(path,allow_pickle=False).tolist()
        rows = [sorted((i for i in ids if v[i]['role']==role),key=lambda i:v[i]['ancestor_id']) for role in ROLES]
        check(len(set(ids))==n*3 and all(len(r)==n for r in rows) and all(
            len({v[i]['ancestor_id'] for i in triple})==1 for triple in zip(*rows,strict=True)), 'triplets')
        panels[n] = np.array(rows)
    check(set(panels[989].flat) < set(panels[993].flat) == set(dev),'panel nesting')
    audit = read(RUN/'inputs.json')
    summary = indexed_table(audit,'support','split source role tier')
    steps = indexed_table(audit,'support_steps','split source role t')
    features = {}
    for phase, expected in [('train',train),('evaluation',cal+dev)]:
        path = OLD/phase/'fields.npz'
        sha(path,R5['fields'][phase]['field_sha256'])
        records = sealed(OLD/phase/'per-row.json',R5['fields'][phase]['stats_sha256'])
        by_row = {item['row']:item for item in records}
        with np.load(path,allow_pickle=False) as data:
            ids = data['rows'].tolist()
            x,y,valid = data['aligned'],data['sham'],data['valid']
        check(ids==expected and sorted(ids)==sorted(by_row),'field rows')
        for i,a,b,mask in zip(ids,x,y,valid,strict=True):
            t,p = np.where(a!=np.arange(196))
            q = a[t,p]
            alt = b[t,p]
            check(mask[t,p].all() and np.array_equal(a==np.arange(196),b==np.arange(196)), 'support')
            checks.match([len(t),mask.sum(),(q!=alt).sum()],
                         [by_row[i][k] for k in ('moved','reliable','sham_changed')],'field',True)
            counts = np.bincount(p,minlength=196)
            first = {j:min(t[p==j]) for j in set(p)}
            rows = []
            for j in range(6):
                moved = int((t==j).sum())
                new = list(first.values()).count(j)
                rows.append([mask[j].sum(),196,196-moved,moved,(a[j]!=b[j]).sum(),new,moved-new])
            extra = [(counts>1).sum(),int(max(counts)>1)]
            for src in (q,alt):
                extra.extend([len(set(src)),len(set(zip(t,src)))-len(set(src)),len(set(zip(p,src)))])
            features[i] = ('zero' if not len(p) else 'low' if len(p)<12 else 'high',
                           np.asarray(rows),np.r_[np.sum(rows,0),extra])
    columns = 'valid fixed_same aligned_same moved sham_changed first_p repeated_p'.split()
    extra = ['p_repeated_cells','clips_with_repeat']+[m+'_'+k for m in ('aligned','sham')
             for k in ('unique_q','q_repeat_steps','unique_pair')]
    for split,subset in [('train',train),('calibration',cal),('989',panels[989].ravel()),('993',panels[993].ravel())]:
        for direction,role in product(DIRS,ROLES):
            if split=='calibration' and role!='real' or split=='train' and role not in ('real',ROLES[DIRS.index(direction)+1]):
                continue
            chosen = [features[i] for i in subset if v[i]['role']==role]
            for level in ('zero','low','high','all'):
                current = [f[2] for f in chosen if level in (f[0],'all')]
                row = summary.pop((split,direction,role,level))
                totals = sum(current,np.zeros(len(columns+extra),int))
                checks.match([len(current),1176*len(current),*totals],
                             [int(row[k]) for k in ['clips','positions']+columns+extra],'field strata',True)
            for t,values in enumerate(np.sum([f[1] for f in chosen],0),2):
                row = steps.pop((split,direction,role,str(t)))
                checks.match(values,[int(row[k]) for k in columns],'field steps',True)
    check(not summary and not steps,'extra support records')
    return cal,dev,panels,{i:(features[i][0],features[i][2][6]) for i in dev}


def scores(cell,cal,dev,cross,checks):
    s,d,a = cell
    tag = f'{s}-{d}-{a}'
    output = {}
    for method in (('D','aligned') if cross else ('D',)):
        name = tag+'-'+method
        ref = (REFERENCE['endpoints'] if method=='D' else R5['trained'])[name]
        path = (B4 if method=='D' else OLD)/'models'/name
        for f,k in [('scores.npz','scores'),('latest.pt','checkpoint'),('complete.json','receipt')]:
            sha(path/f,ref[k+'_sha256'])
        with np.load(path/'scores.npz',allow_pickle=False) as z:
            check(z['cal_indices'].tolist()==cal and z['dev_indices'].tolist()==dev,'archive join')
            output[method] = (z['calibration'],dict(zip(dev,z['original'],strict=True)))
    if cross:
        return output
    path = RUN/'models'/tag
    seal = read(RUN/'admission12.json')['receipts'][tag]
    info = sealed(path/'complete.json',seal)
    check(info['checkpoint_sha256']==ref['checkpoint_sha256'] and tuple(info['conditions'])==MODES and
          info['unchanged'] and info['tag']==tag and info['commit']==RUN.name,'D model identity')
    by_id = {}
    for part in info['files']:
        f = path/part['name']
        sha(f,part['sha256'])
        with np.load(f,allow_pickle=False) as z:
            rows = z['rows'].tolist()
            logits = z['logits']
            check(logits.shape==(part['n'],8) and np.isfinite(logits).all(),'fresh scores')
            for i,x in zip(rows,logits,strict=True):
                check(i not in by_id and (i in cal)==(part['split']=='cal'),'score membership')
                by_id[i] = x
    check(set(by_id)==set(cal+dev),'all scored')
    new = {m:(np.array([by_id[i][j] for i in cal]),{i:by_id[i][j] for i in dev}) for j,m in enumerate(MODES)}
    original,archived = output['D']
    now,observed = new['T0']
    for part,old,fresh in [('cal',original,now),('dev',np.array([archived[i] for i in dev]),
                                                  np.array([observed[i] for i in dev]))]:
        err = np.max(np.abs(old-fresh))
        check(err<=1e-5,'T0 archived score')
        checks.match(err,info['t0'][part]['max_abs'],'T0 receipt')
        for _,rank in TARGETS:
            cut = sorted(original)[-rank]
            checks.match(old>cut,fresh>cut,'T0 archived threshold',True)
            checks.match(old>cut,fresh>sorted(now)[-rank],'T0 replay threshold',True)
    return new


def check_summary(n,name,cells,sw,rows,checks,contrast):
    for d,arm in product((*DIRS,'macro'),(*ARMS,'excess') if contrast else ARMS):
        ds = DIRS if d=='macro' else (d,)
        arms = ARMS if arm=='excess' else (arm,)
        for metric in cells[101,'H','i1d1']:
            array = np.zeros(sw.shape)
            for j,s in enumerate(SEEDS):
                for source in ds:
                    for a,sign in zip(arms,(1,-1)):
                        array[:,j] += sign*cells[s,source,a][metric]/len(ds)
            estimate = (array*sw).sum(1)/3
            lo,hi = np.percentile(estimate[1:],[2.5,97.5])
            own = [estimate[0],lo,hi,*array[0],*(np.mean([array[0,j] for j in range(3) if j!=i]) for i in range(3))]
            row = rows.pop((str(n),name,d,arm,metric))
            checks.match(own,[float(row[k]) for k in ('point','lo','hi','s101','s103','s107','omit101','omit103','omit107')],
                         f'{n} {name} {d} {arm} {metric}')


def verify(stage):
    start = perf_counter()
    check_run()
    check(stage in ('cross','frozen'),'stage')
    info = read(RUN/(stage+'.json'))
    check(info['stage']==stage and info['commit']==RUN.name,'analysis identity')
    cross = stage=='cross'
    checks = Comparisons()
    cal,dev,panels,support = independent_inputs(checks)
    keys = list(product(SEEDS,DIRS,ARMS))
    source = {c:scores(c,cal,dev,cross,checks) for c in keys}
    modes = ('D','aligned') if cross else MODES
    pairs = (('aligned','D'),) if cross else PAIRS
    def table(section,keys):
        return indexed_table(info,stage+'_'+section,keys)
    end = table('endpoints','panel seed source arm method')
    levels = table('levels','panel contrast source arm metric')
    contrasts = table('contrasts','panel contrast source arm metric')
    ex = table('exchanges','panel seed source arm contrast alpha role tier')
    dedup = table('ancestors','panel contrast source arm alpha role')
    rng = np.random.default_rng(5107103)
    nets,equal = {},{}
    for n in (989,993):
        w,cw,sw = [multiplicities(rng,j) for j in (n,400,3)]
        absolute = {m:{} for m in modes}
        paired = {p:{} for p in pairs}
        events = {}
        for role in METRICS:
            nets[n,role] = np.zeros((3,2),int)
        for cell in keys:
            s,d,a = cell
            base = (str(n),str(s),d,a)
            ids = panels[n][[0,1,2] if d=='H' else [0,2,1]]
            controls,values = {},{}
            for mode in modes:
                anchor = mode if cross else 'T0'
                calibration = source[cell][anchor][0]
                cols = np.asarray([[source[cell][mode][1][i] for i in row] for row in ids])
                values[mode] = cols
                series,decisions,cuts = metrics(calibration,cols,w,cw)
                absolute[mode][cell] = series
                controls[mode] = decisions,cuts
                row = end.pop((*base,mode))
                check(row['anchor']==anchor,'threshold source')
                checks.match(list(cuts.values()),[float(row['cut5']),float(row['cut1'])],'T0 cut')
                for metric,draws in series.items():
                    if 'recalibrated' not in metric:
                        checks.match(draws[0],float(row[metric]),metric)
            for left,right in pairs:
                name = left+'-'+right
                l,lc = controls[left]
                r,rc = controls[right]
                diff = {k:v-absolute[right][cell][k] for k,v in absolute[left][cell].items()}
                if a=='i1d1' and n==989:
                    equal.setdefault((name,d),[]).append(diff['equal5|held'][0])
                for (alpha,kind), new in l.items():
                    old = r[alpha,kind]
                    ix = METRICS.index(kind)
                    sign = new.astype(int)-old.astype(int)
                    events.setdefault((name,d,a,alpha,kind),[]).append(sign)
                    for v,k in ((1,'gain'),(-1,'loss')):
                        diff[f'{alpha}|{kind}|{k}'] = (w @ (sign==v).astype(np.int32))/n
                    if alpha=='0.05' and a=='i1d1' and (left,right)==pairs[0]:
                        nets[n,kind][SEEDS.index(s),DIRS.index(d)] = int(sign.sum())
                    delta = values[left][ix].astype(float)-values[right][ix].astype(float)
                    margin = (values[left][ix].astype(float)-lc[alpha])-(values[right][ix].astype(float)-rc[alpha])
                    for lev in ('zero','low','high','all'):
                        take = np.array([lev in ('all',support[i][0]) for i in ids[ix]])
                        repeats = np.array([support[i][1] for i in ids[ix][take]])
                        row = ex.pop((*base,name,alpha,kind,lev))
                        counts = [take.sum(),(delta[take]!=0).sum(),old[take].sum(),new[take].sum(),
                                  (sign[take]==1).sum(),(sign[take]==-1).sum(),repeats.sum(),(repeats>0).sum()]
                        checks.match(counts,[int(row[k]) for k in ('n','changed','right','left','gain','loss','repeat_p','repeated_clips')],
                                     'exchange '+name,True)
                        if take.any():
                            checks.match([z[take].mean() for z in (delta,np.abs(delta),margin,np.abs(margin))],
                                         [float(row[k]) for k in ('logit','abs_logit','margin','abs_margin')], 'logit and margin')
                paired[left,right][cell] = diff
        for m,v in absolute.items():
            check_summary(n,m,v,sw,levels,checks,False)
        for pair,v in paired.items():
            name = '-'.join(pair)
            check_summary(n,name,v,sw,contrasts,checks,True)
            for d,a,(alpha,_),kind in product((*DIRS,'both'),ARMS,TARGETS,METRICS):
                dirs = DIRS if d=='both' else (d,)
                signs = np.vstack([events[name,k,a,alpha,kind] for k in dirs])
                g,l = (signs==1).sum(0),(signs==-1).sum(0)
                counts = [signs.size,g.sum(),l.sum(),np.count_nonzero(g),np.count_nonzero(l),
                          np.count_nonzero(g*l),np.count_nonzero(g+l),*np.bincount(g,minlength=7),*np.bincount(l,minlength=7)]
                row = dedup.pop((str(n),name,d,a,alpha,kind))
                columns = ['events','gain','loss','unique_gain','unique_loss','both_signs','unique_changed']
                checks.match(counts,[int(row[k]) for k in columns+[f'{t}_{j}' for t in 'gl' for j in range(7)]],
                             'unique ancestors',True)
    check(not any((end,levels,contrasts,ex,dedup)),'unexpected records')
    primary = 'aligned-D' if cross else 'T0-T2'
    values = sum(sum(equal[primary,d]) for d in DIRS)
    flags = {k:bool(v) for k,v in gate(nets,values).items()}
    decision = dict(checks=flags,passed=all(flags.values()))
    if not cross:
        decision['spatial_both'] = all(sum(equal[k,d])>0 for k in ('aligned-sham','aligned-T0') for d in DIRS)
    else:
        check(nets[989,'held'].sum(0).tolist()==[-39,92] and nets[989,'fpr'][:,1].sum()==24,'A-R5 net')
    check(info['screen']==decision and primary==info['primary'],'screen')
    for (n,metric),net in nets.items():
        checks.match(net,info['nets'][f'{n}|{metric}'],'primary net',True)
    return dict(status='pass',stage=stage,commit=RUN.name,screen=decision,comparisons=vars(checks),
                result_sha256=sha(RUN/(stage+'.json')),seconds=perf_counter()-start,free_bytes=free())


if __name__=='__main__':
    print(json.dumps(verify(sys.argv[1]),allow_nan=False))
