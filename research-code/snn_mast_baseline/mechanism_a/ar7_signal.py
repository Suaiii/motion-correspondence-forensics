"""CPU signal seal. No reads of counterfactual logits, decisions or head contributions."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from time import perf_counter
import numpy as np
from ar7_core import (A, ARMS, CELLS, CFG, CONDITIONS, EXPORT, LAYERS, RUN, STATS, check, check_run,
                      chunks, groups, report, sha, table, view_index)

GUARD = A['range_guard']
FLOOR = GUARD['sd_floor']
ELEMENTS = CFG['channels']*CFG['channels_per_group']*CFG['positions']


def guard(baseline, changed, dose, mad):
    """Inputs are [clip,target,stat] for exactly the same target steps."""
    check(baseline.shape==changed.shape and baseline.shape[-1]==3, 'matched gate groups')
    n,t = changed.shape[:2]
    total = n*t
    clips = int((dose[...,1]>0).any(1).sum())
    out = dict(n=n,targets=t,changed_clips=clips,changed_fraction=clips/n,
               elements=total*ELEMENTS,changed_elements=int(dose[...,1].sum()),
               element_fraction=dose[...,1].sum()/(total*ELEMENTS),
               history_mad=mad[...,0].mean(),voltage_mad=mad[...,1].mean(),activation_mad=mad[...,2].mean())
    low,high = GUARD['gate_extremes']
    passed = True
    for name,predicate in [('low',lambda x:x<low),('high',lambda x:x>high)]:
        x,y = [predicate(z[:,:,0]) for z in (baseline,changed)]
        delta = int(y.sum())-int(x.sum())
        out.update({name+'_t0':x.mean(),name:y.mean(),name+'_pp':100*delta/total,
                    name+'_worst_step_pp':100*abs(y.sum(0)-x.sum(0)).max()/n})
        passed &= 100*abs(delta)<=total*GUARD['each_extreme_max_abs_change_pp']
    x,y = [np.sqrt(z.var(axis=0,ddof=0).mean(axis=0)) for z in (baseline,changed)]
    ratio = np.maximum(y,FLOOR)/np.maximum(x,FLOOR)
    widths = [z.std(axis=0,ddof=0) for z in (baseline,changed)]
    single = np.maximum(widths[1],FLOOR)/np.maximum(widths[0],FLOOR)
    for i,k in enumerate(STATS):
        out.update({k+'_s0':x[i],k+'_s':y[i],k+'_ratio':ratio[i],k+'_min_step_ratio':single[:,i].min(),
                    k+'_max_step_ratio':single[:,i].max(),k+'_floor0':int(x[i]<FLOOR),k+'_floor':int(y[i]<FLOOR),
                    k+'_step_floors0':int((widths[0][:,i]<FLOOR).sum()),k+'_step_floors':int((widths[1][:,i]<FLOOR).sum())})
    lo,hi = GUARD['rms_sd_ratio']
    return dict(**out,dose_ok=int(clips/n>=GUARD['per_cell_min_changed_activation_clip_fraction']),
                range_ok=int(passed and ((ratio>=lo)&(ratio<=hi)).all()))


def summarize(data, cell, sections, tables):
    seed,d,arm = cell
    gate,dose,mad = [data[k].astype(np.float64) for k in ('gates','dose','mad')]
    check((gate>=0).all() and (gate<=1).all() and (mad>=0).all() and
          (dose[...,1:]==dose[...,1:].astype(int)).all() and (dose[...,1:]<=ELEMENTS).all() and
          np.array_equal(dose[...,1],dose[...,3]+dose[...,4]) and not dose[:,0,:,1].any(), 'signal domains')
    check(np.array_equal(gate[:,1,5:],gate[:,2,5:]) and np.array_equal(mad[:,0,5:],mad[:,1,5:])
          and np.array_equal(dose[:,1,5:],dose[:,2,5:]), 'N and Nlate late-step identity')
    for group,idx in sections.items():
        for j,mode in enumerate(CONDITIONS):
            base = dict(seed=seed,source=d,arm=arm,group=group,method=mode)
            g = gate[idx,j]
            z = dose[idx,j]
            delta = mad[idx,j-1] if j else np.zeros_like(mad[idx,0])
            targets = A['swaps'][mode]['targets'] if j else []
            if j:
                left = targets[0]
                check(not delta[:,:left].any() and not z[:,:left,1].any() and
                      np.array_equal(g[:,:left],gate[idx,0,:left]),'untouched steps')
                result = guard(gate[idx,0][:,targets],g[:,targets],z[:,targets],delta[:,targets])
                tables['guards'].append(dict(**base,**result))
                # Count where a nonzero within-step difference first appears or vanishes.
                chain = delta[:,targets]>0
                levels = delta[:,targets].mean(axis=(0,1))
                changed = chain.sum((0,1))
                upstream = np.concatenate((np.zeros_like(chain[:,:,:1]),chain[:,:,:-1]),axis=2)
                starts = (chain & ~upstream).sum((0,1))
                ends = (~chain & upstream).sum((0,1))
                for i,name in enumerate(LAYERS):
                    tables['layers'].append(dict(**base,layer=name,clip_steps=len(idx)*len(targets),
                        changed=changed[i],appeared=starts[i],vanished=ends[i],mad=levels[i]))
            for t in range(8):
                values = g[:,t]
                a = z[:,t]
                row = dict(**base,t=t,target=int(t in targets),n=len(idx),
                           activation=a[:,0].mean(),active_elements=int(a[:,2].sum()),
                           increased=int(a[:,3].sum()),decreased=int(a[:,4].sum()),
                           changed_clips=int((a[:,1]>0).sum()),elements=len(idx)*ELEMENTS,
                           low=int((values[:,0]<.01).sum()),high=int((values[:,0]>.99).sum()))
                for i,name in enumerate(STATS):
                    row[name]=values[:,i].mean()
                    row[name+'_between_sd']=values[:,i].std(ddof=0)
                row.update({name+'_mad':v for name,v in zip(LAYERS[:3],delta[:,t,:3].mean(0),strict=True)})
                tables['steps'].append(row)


def validity(rows):
    output = {}
    for arm in ARMS:
        output[arm]={}
        for mode in CONDITIONS[1:]:
            use = [r for r in rows if r['arm']==arm and r['method']==mode and r['group'] in CFG['required_groups']]
            check(len(use)==18 and len({(r['seed'],r['source'],r['group']) for r in use})==18,'all guard cells')
            output[arm][mode] = dict(cells=len(use),dose=sum(r['dose_ok'] for r in use),
                                     scale=sum(r['range_ok'] for r in use),
                                     valid=all(r['dose_ok'] and r['range_ok'] for r in use))
    return output


def main():
    start = perf_counter()
    check_run()
    views,splits = view_index()
    tables = dict(guards=[],steps=[],layers=[])
    for cell in CELLS:
        data = chunks(cell,splits,('gates','dose','mad'))
        summarize(data,cell,groups(views,splits,cell[1]),tables)
    guards = validity(tables['guards'])
    exports = {k:table(EXPORT/(k+'.csv'),v) for k,v in tables.items()}
    report(RUN/'signal.json',dict(commit=RUN.name,status='pass',validity=guards,exports=exports,
            admission_sha256=sha(RUN/'admission12.json'),seconds=perf_counter()-start))
    print('sealed signal tables',sha(RUN/'signal.json'),flush=True)


if __name__=='__main__':
    main()
