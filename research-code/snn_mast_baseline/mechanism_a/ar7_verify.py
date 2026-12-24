"""Independent A-R7 audit. Rebuild joins and statistics without the main analysis. Writes stdout only."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from itertools import product
from fractions import Fraction
import json
from time import perf_counter
import numpy as np
import torch
from ar5_recheck import ARMS, DIRS, METRICS, ROLES, SEEDS, TARGETS, Comparisons, check, multiplicities
from ar6_verify import metrics, indexed_table
from ar7_check_signal import audit_groups, head_replay
from ar7_core import B4, R6, REFERENCE, RUN, SHARED, check_run, read, sealed, sha

MODES = ('T0','N','Nlate','F')
PAIRS = (('T0','N'),('F','Nlate'),('T0','Nlate'),('T0','F'))


def independent_inputs(checks):
    from pathlib import Path
    entries = sealed(B4/'views.json',R6['inputs']['inputs']['views_sha256'])['rows']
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
    return cal,dev,panels


def scores(cell,cal,dev,panels,tables,guards,checks):
    s,d,a = cell
    tag = f'{s}-{d}-{a}'
    folder = B4/'models'/(tag+'-D')
    ref = REFERENCE['endpoints'][tag+'-D']
    for f,k in [('scores.npz','scores'),('latest.pt','checkpoint'),('complete.json','receipt')]:
        sha(folder/f,ref[k+'_sha256'])
    with np.load(folder/'scores.npz',allow_pickle=False) as z:
        check(z['cal_indices'].tolist()==cal and z['dev_indices'].tolist()==dev,'archive join')
        original = z['calibration']
        archived = dict(zip(dev,z['original'],strict=True))
    path = RUN/'models'/tag
    seal = read(RUN/'admission12.json')['receipts'][tag]
    info = sealed(path/'complete.json',seal)
    check(info['checkpoint_sha256']==ref['checkpoint_sha256'] and tuple(info['conditions'])==MODES and
          info['unchanged'] and info['tag']==tag and info['commit']==RUN.name and
          info['inputs_sha256']==sha(RUN/'inputs.json') and info['state_sha256']==R6['models'][tag]['state_sha256'],
          'D model identity')
    by_id, arrays = {},{}
    for part in info['files']:
        f = path/part['name']
        sha(f,part['sha256'])
        with np.load(f,allow_pickle=False) as z:
            rows = z['rows'].tolist()
            logits = z['logits']
            check(logits.shape==(part['n'],4) and np.isfinite(logits).all(),'fresh scores')
            for i,x in zip(rows,logits,strict=True):
                check(i not in by_id and (i in cal)==(part['split']=='cal'),'score membership')
                by_id[i]=x
            for name in z.files:
                arrays.setdefault(name,[]).append(z[name])
    data = {k:np.concatenate(v) for k,v in arrays.items()}
    check(set(by_id)==set(cal+dev) and all(np.isfinite(v).all() for v in data.values()),'scored IDs')
    new = {m:(np.array([by_id[i][j] for i in cal]),{i:by_id[i][j] for i in dev}) for j,m in enumerate(MODES)}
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
    for i,(_,rank) in enumerate(TARGETS):
        checks.match(data['logits']>sorted(now)[-rank],data['decisions'][...,i],'fixed decisions',True)
    state=torch.load(folder/'latest.pt',weights_only=True,map_location='cpu',mmap=True)['model']
    head=read(RUN/'head.json')['models'][tag]
    parts,offset,err = head_replay(state,data,tag,head,checks)
    audit_groups(cell,data,panels,cal,parts,offset,tables,checks,guards)
    return new,err,len(info['files'])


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
            for j,seed in enumerate(SEEDS):
                remaining = [a for a in range(3) if a!=j]
                for key,vals in [(f's{seed}',array[1:,j]),(f'omit{seed}',array[1:,remaining].sum(1)/2)]:
                    checks.match(np.percentile(vals,[2.5,97.5]),[float(row[key+'_lo']),float(row[key+'_hi'])],key)



def verify():
    start = perf_counter()
    torch.set_num_threads(1)
    check_run()
    info = read(RUN/'stats.json')
    signals = sealed(RUN/'signal.json',info['signal_sha256'])
    head = sealed(RUN/'head.json',info['head_sha256'])
    check(info['commit']==signals['commit']==head['commit']==RUN.name and info['status']=='pass' and
          info['signal_sha256']==head['signal_sha256'] and info['primary']=='T0-N','identities')
    checks = Comparisons()
    cal,dev,panels = independent_inputs(checks)
    schema = 'seed source arm group method'
    tables = {k:indexed_table(signals if k in ('layers','guards','steps') else head,k,schema+tail)
              for k,tail in [('guards',''),('steps',' t'),('layers',' layer'),('scores',''),('readout',' t')]}
    keys = list(product(SEEDS,DIRS,ARMS))
    guards = {a:{k:[] for k in MODES[1:]} for a in ARMS}
    source,errors,pieces = {},[],0
    for c in keys:
        source[c],err,num = scores(c,cal,dev,panels,tables,guards,checks)
        errors.append(err)
        pieces += num
    check(not any(tables.values()),'extra signal or readout records')
    valid = {}
    for arm,methods in guards.items():
        valid[arm]={}
        for k,flags in methods.items():
            check(len(flags)==18, 'all required cells')
            a,b = map(int,np.sum(flags,axis=0))
            valid[arm][k]=dict(cells=18,dose=a,scale=b,valid=a==b==18)
    check(valid==signals['validity'],'per-cell validity')
    end = indexed_table(info,'endpoints','panel seed source arm method')
    levels = indexed_table(info,'levels','panel contrast source arm metric')
    contrasts = indexed_table(info,'contrasts','panel contrast source arm metric')
    ex = indexed_table(info,'exchanges','panel seed source arm contrast alpha role')
    dedup = indexed_table(info,'ancestors','panel contrast source arm alpha role')
    rng = np.random.default_rng(5107103)
    nets = {k:np.zeros((3,2),int) for k in METRICS}
    equal,exact = {},{}
    def share(x):
        real,_,fake=x
        cut=sorted(real,reverse=True)[len(real)//20]
        greater=int(np.count_nonzero(real>cut))
        boundary=Fraction(len(real)-20*greater,20*int((real==cut).sum()))
        return (int((fake>cut).sum())+int((fake==cut).sum())*boundary)/len(real)
    for n in (989,993):
        w,cw,sw = [multiplicities(rng,j) for j in (n,400,3)]
        absolute = {m:{} for m in MODES}
        paired = {p:{} for p in PAIRS}
        events = {}
        for cell in keys:
            s,d,a = cell
            base = (str(n),str(s),d,a)
            ids = panels[n][[0,1,2] if d=='H' else [0,2,1]]
            controls,values = {},{}
            for mode in MODES:
                calibration = source[cell]['T0'][0]
                cols = np.asarray([[source[cell][mode][1][i] for i in row] for row in ids])
                values[mode] = cols
                series,decisions,cuts = metrics(calibration,cols,w,cw)
                absolute[mode][cell] = series
                controls[mode] = decisions
                row = end.pop((*base,mode))
                check(row['anchor']=='T0','threshold source')
                checks.match(list(cuts.values()),[float(row['cut5']),float(row['cut1'])],'T0 cut')
                for metric,draws in series.items():
                    if 'recalibrated' not in metric:
                        checks.match(draws[0],float(row[metric]),metric)
            for left,right in PAIRS:
                name = left+'-'+right
                l,r = controls[left],controls[right]
                diff = {k:v-absolute[right][cell][k] for k,v in absolute[left][cell].items()}
                if name=='T0-N':
                    equal[n,cell]=diff['equal5|held']
                    exact[n,cell]=share(values[left])-share(values[right])
                for (alpha,kind), new in l.items():
                    old = r[alpha,kind]
                    ix = METRICS.index(kind)
                    sign = new.astype(int)-old.astype(int)
                    events.setdefault((name,d,a,alpha,kind),[]).append(sign)
                    for v,k in ((1,'gain'),(-1,'loss')):
                        diff[f'{alpha}|{kind}|{k}'] = (w @ (sign==v).astype(np.int32))/n
                    if n==989 and alpha=='0.05' and a=='i1d1' and name=='T0-N':
                        nets[kind][SEEDS.index(s),DIRS.index(d)] = int(sign.sum())
                    delta = values[left][ix].astype(float)-values[right][ix].astype(float)
                    row = ex.pop((*base,name,alpha,kind))
                    counts = [n,new.sum(),old.sum(),(sign==1).sum(),(sign==-1).sum(),sign.sum(),(delta!=0).sum()]
                    checks.match(counts,[int(row[k]) for k in ('n','left','right','gain','loss','net','changed_score')],
                                 'exchange '+name,True)
                    checks.match([delta.mean(),np.abs(delta).mean()],
                                 [float(row[k]) for k in ('delta','abs_delta')],'logit')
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
    for k,net in nets.items():
        checks.match(net,info['nets'][k],'net decisions',True)
    def per_seed(n,arm):
        return np.array([[equal[n,(seed,d,arm)] for d in DIRS] for seed in SEEDS])
    first = per_seed(989,'i1d1')
    def exact_grid(n):
        return np.array([[exact[n,(s,d,'i1d1')] for d in DIRS] for s in SEEDS])
    direct = exact_grid(989)
    def positive(x):
        return bool(x>0)
    gap = (first-per_seed(989,'i1d0')).mean(1).T
    rng = np.random.default_rng(5107103)
    for size in (989,400,3):
        weights = multiplicities(rng,size)
    ci = np.percentile((gap[1:]*weights[1:]).sum(1)/3,[2.5,97.5])
    checks2 = dict(dose=valid['i1d1']['N']['dose']==18,scale=valid['i1d1']['N']['scale']==18,
        matched_macro=bool(direct.sum()>=Fraction(6,50)),both_directions=all(map(positive,direct.sum(0))),
        all_omissions=all(positive(np.delete(direct,j,axis=0).sum()) for j in range(3)),
        nested=positive(exact_grid(993).sum()),fixed_held=bool(nets['held'].sum()>0),
        fixed_fpr=bool(max(nets['fpr'].sum(0))<=14),fixed_seen=bool(nets['seen'].sum()>=-118))
    decision = dict(checks=checks2,passed=all(checks2.values()),
        age_eligible={arm:valid[arm]['Nlate']['valid'] and valid[arm]['F']['valid'] for arm in ARMS},
        discrete_clue=bool(all(valid[arm]['N']['valid'] for arm in ARMS) and gap[0].mean()>0 and ci[0]>0))
    check(info['screen']==decision,'predeclared screen')
    return dict(status='pass',commit=RUN.name,stage='stats',screen=decision,comparisons=vars(checks),
                result_sha256=sha(RUN/'stats.json'),signal_sha256=sha(RUN/'signal.json'),chunks=pieces,
                reconstructed_logits=len(keys)*len(MODES)*(len(cal)+len(dev)),head_max=max(errors),
                seconds=perf_counter()-start)


if __name__=='__main__':
    print(json.dumps(verify(),allow_nan=False))
