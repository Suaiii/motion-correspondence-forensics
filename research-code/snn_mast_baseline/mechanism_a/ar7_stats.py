"""A-R7 registered contrasts. The paired resampling kernels are frozen at A-R6."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from fractions import Fraction
from itertools import product
from time import perf_counter
import numpy as np
import ar6_stats as shared
from ar7_core import (A, ARMS, CELLS, CFG, CONDITIONS, DIRECTIONS, EXPORT, KINDS, PAIRS, REFERENCE, RUN,
                      SEEDS, TARGETS, check, check_run, chunks, cuts, label, panel, read, report,
                      sha, table, view_index)


def matched(real,fake):
    n = len(real)
    goal = Fraction(n,20)
    cut = np.sort(real)[-((n+19)//20)]
    portion = (goal-int((real>cut).sum())) / int((real==cut).sum())
    return (int((fake>cut).sum())+portion*int((fake==cut).sum()))/n


def summarize(matrix,sw):
    out = shared.summarize(matrix,sw)
    for i,seed in enumerate(SEEDS):
        for name,data in [(f's{seed}',matrix[1:,i]),(f'omit{seed}',np.delete(matrix[1:],i,axis=1).mean(1))]:
            out[name+'_lo'],out[name+'_hi'] = np.quantile(data,[.025,.975])
    return out


def aggregate(n,name,cells,sw,out,contrast):
    for d,arm in product((*DIRECTIONS,'macro'),(*ARMS,'excess') if contrast else ARMS):
        for key in cells[CELLS[0]]:
            def series(s,a):
                if d=='macro':
                    return (cells[s,'H',a][key]+cells[s,'W',a][key])/2
                return cells[s,d,a][key]
            matrix = np.column_stack([series(s,arm) if arm!='excess' else
                                      series(s,ARMS[0])-series(s,ARMS[1]) for s in SEEDS])
            out.append(dict(panel=n,contrast=name,source=d,arm=arm,metric=key,**summarize(matrix,sw)))


def transfers(base,x,y,thresholds,w,rows,flags):
    result = {}
    for (alpha,_),cut in zip(TARGETS,thresholds,strict=True):
        for role,left,right in zip(KINDS,x,y,strict=True):
            a,b = left>cut,right>cut
            plus,minus = a&~b,b&~a
            check(plus.sum()-minus.sum()==a.sum()-b.sum(),'transition arithmetic')
            for k,mask in [('gain',plus),('loss',minus)]:
                result[f'{alpha}|{role}|{k}'] = shared.credited(w,mask)
            flags.setdefault((base['contrast'],base['source'],base['arm'],alpha,role),[]).append((plus,minus))
            delta = left.astype(float)-right
            rows.append(dict(**base,alpha=alpha,role=role,n=len(a),left=a.sum(),right=b.sum(),
                        gain=plus.sum(),loss=minus.sum(),net=a.sum()-b.sum(),changed_score=(delta!=0).sum(),
                        delta=delta.mean(),abs_delta=np.abs(delta).mean()))
    return result


def screen(validity,eq,net,interaction):
    rules = A['screen_pp']
    d = eq[989,'i1d1']
    checks = dict(dose=validity['i1d1']['N']['dose']==18,scale=validity['i1d1']['N']['scale']==18,
        matched_macro=100*d.sum()>=rules['matched5_macro_min']*6,
        both_directions=min(d.sum(0))>0,all_omissions=min(d.sum()-d.sum(1))>0,
        nested=eq[993,'i1d1'].sum()>0,fixed_held=net['held'].sum()>0,
        fixed_fpr=100*net['fpr'].sum(0).max()<=rules['fixed5_each_direction_fpr_max']*989*3,
        fixed_seen=100*net['seen'].sum()>=rules['fixed5_seen_macro_min']*989*6)
    excess = d.sum()-eq[989,'i1d0'].sum()
    return dict(checks=checks,passed=all(checks.values()),
        age_eligible={arm:all(validity[arm][k]['valid'] for k in ('Nlate','F')) for arm in ARMS},
        discrete_clue=all(validity[arm]['N']['valid'] for arm in ARMS) and excess>0 and interaction['lo']>0)


def main():
    start = perf_counter()
    check_run()
    signal,head = read(RUN/'signal.json'),read(RUN/'head.json')
    check(head['status']==signal['status']=='pass' and head['commit']==signal['commit']==RUN.name and
          head['signal_sha256']==sha(RUN/'signal.json'),'sealed signal first')
    for stage in (signal,head):
        for k,v in stage['exports'].items():
            sha(EXPORT/(k+'.csv'),v['sha256'])
    views,splits = view_index()
    data = {c:chunks(c,splits,('logits','decisions')) for c in CELLS}
    rng = np.random.default_rng(A['bootstrap']['seed'])
    tables = dict(endpoints=[],levels=[],contrasts=[],exchanges=[],ancestors=[])
    nets = {k:np.zeros((3,2),int) for k in KINDS}
    eq = {}
    for n in A['panels_in_order']:
        ordered = panel(n,views)
        idx = np.searchsorted(splits['development_test'],ordered)
        check(np.array_equal(splits['development_test'][idx],ordered),'dev ids')
        w,cw,sw = [shared.counts(rng,j) for j in (n,400,3)]
        levels,contrasts,flags = {m:{} for m in CONDITIONS},{p:{} for p in PAIRS},{}
        for a in ARMS:
            eq[n,a] = np.empty((3,2),object)
        for cell in CELLS:
            s,d,a = cell
            i,j = SEEDS.index(s),DIRECTIONS.index(d)
            use = idx if d=='H' else idx[[0,2,1]]
            logits = data[cell]['logits']
            cal = logits[:400,0]
            thresholds = shared.cut_draws(cal,cw)
            fixed = cuts(cal)
            check(fixed==[v[0] for v in thresholds] and
                  np.array_equal(data[cell]['decisions'],logits[...,None]>np.array(fixed)), 'T0 decision anchors')
            base = dict(panel=n,seed=s,source=d,arm=a)
            x,exact = {},{}
            for col,m in enumerate(CONDITIONS):
                x[m] = logits[400:,col][use]
                vals = shared.operating(x[m],w,thresholds)
                levels[m][cell] = vals
                exact[m] = matched(x[m][0],x[m][2])
                check(abs(float(exact[m])-vals['equal5|held'][0])<1e-12,'tie fraction')
                if m=='T0':
                    ref = REFERENCE['panels'][str(n)]['cells'][label(cell)+'-D']
                    check(all(abs(ref[k]-vals['0.05|fixed|'+k][0])<1e-12 for k in KINDS),'T0 fixed B4')
                tables['endpoints'].append(dict(**base,method=m,anchor='T0',cut5=fixed[0],cut1=fixed[1],
                        **{k:v[0] for k,v in vals.items() if 'recalibrated' not in k}))
            eq[n,a][i,j] = exact['T0']-exact['N']
            for p in PAIRS:
                left,right = p
                obj = dict(**base,contrast='-'.join(p))
                changes = transfers(obj,x[left],x[right],fixed,w,tables['exchanges'],flags)
                diff = {k:v-levels[right][cell][k] for k,v in levels[left][cell].items()}
                for alpha,_ in TARGETS:
                    for r,kind in enumerate(KINDS):
                        delta = changes[f'{alpha}|{kind}|gain']-changes[f'{alpha}|{kind}|loss']
                        check(np.max(np.abs(delta-diff[f'{alpha}|fixed|{kind}']))<1e-12,'paired transitions')
                        if n==989 and p==PAIRS[0] and a=='i1d1' and alpha=='0.05':
                            nets[kind][i,j]=(x[left][r]>fixed[0]).sum()-(x[right][r]>fixed[0]).sum()
                contrasts[p][cell] = {**diff,**changes}
        for name,values in levels.items():
            aggregate(n,name,values,sw,tables['levels'],False)
        for pair,values in contrasts.items():
            aggregate(n,'-'.join(pair),values,sw,tables['contrasts'],True)
        shared.unique(n,flags,tables['ancestors'])
        print(n,'paired estimates complete',flush=True)
    interaction, = [r for r in tables['contrasts'] if (r['panel'],r['contrast'],r['source'],r['arm'],r['metric'])==
                    (989,'T0-N','macro','excess','equal5|held')]
    result = screen(signal['validity'],eq,nets,interaction)
    exports = {k:table(EXPORT/(k+'.csv'),v) for k,v in tables.items()}
    report(RUN/'stats.json',dict(commit=RUN.name,status='pass',primary='T0-N',screen=result,exports=exports,
        signal_sha256=sha(RUN/'signal.json'),head_sha256=sha(RUN/'head.json'),bootstrap=A['bootstrap'],
        nets={k:v.tolist() for k,v in nets.items()},seconds=perf_counter()-start))


if __name__=='__main__':
    main()
