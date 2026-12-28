"""Read-only CPU recomputation. No imports from selection, inference or primary statistics."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
from math import hypot
from pathlib import Path
from time import perf_counter
import numpy as np
from contract import (A2,B4,CELLS,REF,ROLES,RUN,S,check,label,read,same,sealed,sha,validate_snapshot)
from recount import records,totals


def expanded(rng,n):
    mass = rng.multinomial(n,[1/n]*n,size=4000)
    return np.vstack((np.arange(n,dtype=np.int32),np.repeat(np.tile(np.arange(n,dtype=np.int32),4000),mass.reshape(-1)).reshape(4000,n)))


def audit_logits(score,cal,groups,real_draw):
    # Explicit resampled indices instead of CDF weights. Work in integer counts until final division.
    n = groups.shape[1]
    cuts = np.partition(cal[real_draw],[379,395],axis=1)[:,[379,395]]
    output = {}
    for k,cond in enumerate('UPC'):
        real = score[k,0][groups]
        pos = n-int(np.ceil(n*.05))
        boundary = np.partition(real,pos,axis=1)[:,pos,None]
        fraction = (n*.05-(real>boundary).sum(1))/(real==boundary).sum(1)
        for ri,role in enumerate(('fpr','seen','held')):
            samples = real if ri==0 else score[k,ri][groups]
            output['equal5',cond,role] = ((samples>boundary).sum(1)+fraction*(samples==boundary).sum(1))*100/n
            for j,level in enumerate(('5','1')):
                output['fixed'+level,cond,role] = (samples>cuts[0,j]).sum(1)*100/n
                output['recal'+level,cond,role] = (samples>cuts[:,j,None]).sum(1)*100/n
        for mode in ('equal5','fixed5','fixed1','recal5','recal1'):
            output[mode,cond,'E'] = (100+output[mode,cond,'fpr']-output[mode,cond,'held'])/2
    return output


def check_pairs(a,table):
    data = a['activity']
    check(data.shape==(798,7,20),'selection corpus')
    flags = 0
    for i in range(7):
        candidates = {}
        for j in range(20):
            sample = data[:,i,j]
            r,f = sample[:399],sample[399:]
            if np.ptp(r)==np.ptp(f)==0:
                continue
            sd = hypot(r.std(ddof=1),f.std(ddof=1))/np.sqrt(2)
            candidates[j] = ((f.mean()-r.mean())/sd,sample.mean(),sample.std(ddof=1))
        p = min(candidates,key=lambda k:(-abs(candidates[k][0]),k))
        def distance(k):
            return hypot(candidates[k][1]-candidates[p][1],candidates[k][2]-candidates[p][2])
        c = min(set(candidates)-{p},key=lambda k:(distance(k),k))
        row = table[i]
        check(len(candidates)==int(row['eligible']) and int(row['p'])==p and int(row['c'])==c and
              a['channels'][:,i].tolist()==[20*i+p,20*i+c],'mask')
        for k,s in [(p,'p'),(c,'c')]:
            check(np.allclose(candidates[k],[float(row[s+'_'+m]) for m in ('d','mean','sd')],rtol=1e-10,atol=1e-11),'pair effect')
        gap = abs(candidates[p][1]-candidates[c][1])*np.sqrt(2)/hypot(candidates[p][2],candidates[c][2])
        flag = gap>.25 or not .8<=candidates[p][2]/candidates[c][2]<=1.25
        check(flag==bool(int(row['activity_flag'])) and abs(distance(c)-float(row['distance']))<1e-11,'matching')
        flags += int(flag)
    return flags


def check_counts(scores,cal,tag,n,rows,counts):
    for mode,cut in [('fixed5',sorted(cal,reverse=True)[20]),('fixed1',sorted(cal,reverse=True)[4])]:
        positive = [[set(np.flatnonzero(x>cut)) for x in v] for v in scores]
        for ix,k in enumerate('UPC'):
            r = counts[n,tag,mode,k]
            check([int(r[m]) for m in ('fp','seen_hit','held_hit')]==list(map(len,positive[ix])) and
                  np.float32(r['threshold'])==cut,'absolute decisions')
        for b,a in [('U','P'),('C','P'),('U','C')]:
            base,new = (positive['UPC'.index(c)] for c in (b,a))
            row = rows[n,tag,mode,b,a]
            for role,(up,down) in enumerate([('fp_added','fp_corrected'),('seen_found','seen_lost'),('held_found','held_lost')]):
                check(int(row[up])==len(new[role]-base[role]) and int(row[down])==len(base[role]-new[role]),'exchange')


def check_dose(a,ix,n,tag,rows):
    channels = a['channels']
    diag = a['dose']
    check(diag.shape==(2979,2,7,11) and np.isfinite(diag).all(),'dose shape')
    for j,cond in enumerate('PC'):
        for role,idx in zip(('real','seen','held'),ix,strict=True):
            block = diag[idx,j]
            check(np.all(block[:,:,1]==block[:,:,9]+block[:,:,10]) and
                  np.all((block[:,:,:6]>=0)&(block[:,:,:6]<=1372)) and
                  np.allclose(block[:,:,8],block[:,:,7]-block[:,:,6],rtol=0,atol=1e-9),'dose identities')
            for i in range(7):
                r = rows[n,tag,role,cond,i]
                check(int(r['channel'])==channels[j,i]%20 and int(r['positions'])==1372*n and
                      int(r['changed_clips'])==np.count_nonzero(block[:,i,1]),'dose denominator')
                fields = ('l1','changed','u_zero','donor_zero','u_sat','donor_sat','sum_u','sum_donor','signed','up','down')
                check(np.allclose(block[:,i].sum(0),[float(r[k]) for k in fields],rtol=1e-11,atol=1e-8),'dose sum')


def audit_intervals(rows,raw,seeds):
    cache = {}
    def lookup(d,arm,mode,c,role):
        key = d,arm,mode,c,role
        if key not in cache:
            if d=='macro':
                x = sum(lookup(di,arm,mode,c,role) for di in 'HW')/2
            elif arm=='i1d1-i1d0':
                x = lookup(d,'i1d1',mode,c,role)-lookup(d,'i1d0',mode,c,role)
            else:
                x = np.array([raw[s,d,arm][mode,c,role] for s in (101,103,107)]).T
            cache[key] = x
        return cache[key]
    error = 0
    checked = 0
    for r in rows:
        d,arm,mode,m,metric = [r[k] for k in ('train','arm','mode','measure','metric')]
        role = metric.split('_')[0]
        if len(m)==1:
            values = lookup(d,arm,mode,m,role)
        else:
            left,right = m.split('to')
            if role=='gain':
                gain = lambda c: lookup(d,arm,mode,c,'held')-lookup(d,arm,mode,c,'fpr')
                values = (gain(right)-gain(left))/2
            else:
                values = lookup(d,arm,mode,right,role)-lookup(d,arm,mode,left,role)
        estimates = {'':np.take_along_axis(values,seeds,axis=1).mean(1)}
        for i,s in enumerate(('101','103','107')):
            estimates['seed'+s] = values[:,i]
            estimates['omit'+s] = (values[:,(i+1)%3]+values[:,(i+2)%3])/2
        for field,v in estimates.items():
            names = (field,field+'_lo',field+'_hi') if field else ('point','lo','hi')
            result = np.r_[v[0],np.percentile(v[1:],[2.5,97.5])]
            error = max(error,float(np.abs(result-[float(r[k]) for k in names]).max()))
            checked += 3
    check(error<1e-9 and checked==18900,'paired interval discrepancy')
    return error,checked


def key(r):
    return '-'.join(r[k] for k in ('seed','train','arm'))


def main(source=RUN):
    started = perf_counter()
    out = source/'export'
    validate_snapshot()
    stats = read(source/'stats.json')
    audit = sealed(source/'admitted12.json',stats['admitted_sha256'])
    for name,z in stats['tables'].items():
        sha(out/(name+'.csv'),z['sha256'])
        check(len(records(out,name))==z['rows'],'table size')
    _,gate = totals(out)
    check(gate==stats['gate'],'screen')
    matches = {(key(r),int(r['group'])):r for r in records(out,'matches')}
    dose = {(int(r['panel']),key(r),r['role'],r['condition'],int(r['group'])):r for r in records(out,'dose')}
    changes = {(int(r['panel']),key(r),r['mode'],r['before'],r['after']):r for r in records(out,'exchanges')}
    counts = {(int(r['panel']),key(r),r['mode'],r['condition']):r for r in records(out,'endpoints')}
    check([len(x) for x in (matches,dose,changes,counts)]==[84,1008,144,216],'unique keys')
    ref = sealed(B4/'views.json',read(source/'inputs.json')['inputs']['views_sha256'])
    views = {v['row']:v for v in ref['rows']}
    dev = sorted(i for i,r in views.items() if r['split']=='development_test')
    cal = sorted(i for i,r in views.items() if r['split']=='calibration')
    rng = np.random.Generator(np.random.PCG64(5107103))
    err,compared = 0,0
    for n in (989,993):
        w,cw,sw = (expanded(rng,k) for k in (n,400,3))
        ids = np.load(Path(S['panel_path'])/S['source_index'][str(n)]['file'],allow_pickle=False)
        by_role = {role:sorted([i for i in ids if views[i]['role']==role],key=lambda i:views[i]['ancestor_id']) for role in ROLES}
        check(len({tuple(views[i]['ancestor_id'] for i in r) for r in by_role.values()})==1,'triplet identities')
        local = {i:k for k,i in enumerate(dev)}
        raw = {}
        for cell in CELLS:
            seed,d,arm = cell
            tag = label(cell)
            path = source/'models'/tag
            seal = sealed(path/'complete.json',audit['models'][tag])
            sha(path/'paired.npz',seal['sha256'])
            b = B4/'models'/(tag+'-D')/'scores.npz'
            sha(b,REF[tag+'-D']['scores_sha256'])
            ar = A2/'models'/(tag+'-D.npz')
            sha(ar,read(source/'inputs.json')['models'][tag]['ar2_sha256'])
            roles = ROLES if d=='H' else (ROLES[0],ROLES[2],ROLES[1])
            ix = np.asarray([[local[i] for i in by_role[r]] for r in roles])
            with np.load(path/'paired.npz') as a,np.load(b) as clean,np.load(ar) as codec:
                same(a['dev'],dev,'development')
                same(a['cal_ids'],cal,'calibration')
                wanted = [i for role in roles[:2] for i in sorted(views) if views[i]['split']=='train' and views[i]['role']==role]
                same(a['train'],wanted,'training pool')
                cuts = sorted(clean['calibration'],reverse=True)
                check(np.array_equal(a['calibration'],clean['calibration']) and np.array_equal(a['empty'],a['scores'][:,0]),'null')
                for x,y in [(a['cal_replay'],clean['calibration']),(a['raw'],clean['original']),(a['scores'][:,0],codec['scores'][2])]:
                    check(abs(x-y).max()<=1e-5 and all(np.array_equal(x>cuts[r],y>cuts[r]) for r in (20,4)),'archived decisions')
                if n==989:
                    check_pairs(a,[matches[tag,i] for i in range(7)])
                check_dose(a,ix,n,tag,dose)
                scores = np.moveaxis(a['scores'][ix],-1,0)
                check_counts(scores,a['calibration'],tag,n,changes,counts)
                raw[cell] = audit_logits(scores,a['calibration'],w,cw)
        delta,num = audit_intervals([x for x in records(out,'intervals') if int(x['panel'])==n],raw,sw)
        err,compared = max(delta,err),num+compared
        print('audited',n,num,delta,flush=True)
    return dict(status='pass',commit=source.name,gate=gate,stats_sha256=sha(source/'stats.json'),
          pairs=len(matches),dose_rows=len(dose),exchanges=len(changes),values=compared,max_error=err,
          seconds=perf_counter()-started)


if __name__=='__main__':
    print(json.dumps(main(),allow_nan=False))
