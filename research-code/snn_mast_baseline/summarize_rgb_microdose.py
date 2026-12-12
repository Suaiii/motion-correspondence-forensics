"""Paired ancestor statistics for the frozen RGB perturbation assay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HEADS=('i1d1','i1d0')
ROLES=('all','real','HunyuanVideo','Wan2.1')


def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def estimated(weights, values, mask):
    v=np.asarray(values,float); keep=np.asarray(mask,bool)
    numerator=weights @ (v*keep).reshape(-1,3).sum(-1)
    denominator=weights @ keep.reshape(-1,3).sum(-1)
    y=np.divide(numerator,denominator,where=denominator>0,out=np.full(len(numerator),np.nan))
    good=y[1:][np.isfinite(y[1:])]
    if not len(good) or not np.isfinite(y[0]): return dict(point=None,paired_95=None,n=int(keep.sum()))
    return dict(point=float(y[0]),paired_95=np.quantile(good,[.025,.975]).tolist(),n=int(keep.sum()))


def average_seed(weights, values, masks):
    # Seeds are fixed; within a draw score each seed on its own allowed clip set.
    draws=[]
    for val,keep in zip(values,masks,strict=True):
        v=np.asarray(val,float); m=np.asarray(keep,bool)
        num=weights@(v*m).reshape(-1,3).sum(-1); den=weights@m.reshape(-1,3).sum(-1)
        draws.append(np.divide(num,den,where=den>0,out=np.full(len(num),np.nan)))
    y=np.mean(draws,axis=0); good=y[1:][np.isfinite(y[1:])]
    return dict(point=float(y[0]) if np.isfinite(y[0]) else None,paired_95=np.quantile(good,[.025,.975]).tolist() if len(good) else None,
                per_seed_n=[int(np.asarray(m).sum()) for m in masks])


def compute(d,c):
    seq=d['rows']; roles=np.array([x['role'] for x in seq]); n=len(seq)//3
    groups=[{x['ancestor_id'] for x in seq[i:i+3]} for i in range(0,len(seq),3)]
    if len(seq)!=n*3 or not np.array_equal(roles,np.tile(ROLES[1:],n)) or any(len(x)!=1 for x in groups) or len(set.union(*groups))!=n:
        raise ValueError('Unexpected pairing')
    rng=np.random.default_rng(c['paired_bootstrap_seed']); w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),c['paired_bootstrap_draws'])]);
    out={}; seeds=['17','29','43']; names=list(d['delivery_detail'][0]); phase={}
    def unpack(seed,arm,a,label):
        archive=d['archive'][seed][arm]; cut=archive['cuts'][a]; iqr=archive['cal_iqr']; h=d['scores'][seed][arm]
        if not np.isfinite(iqr) or iqr<=0: raise ValueError('Invalid archive logit calibration spread')
        base=np.array(h['zero']); next=np.array(h[label]); return (base>cut,next>cut,abs(base-cut)/iqr,abs(next-base)/iqr)
    for label in names:
        entry={}; out[label]=entry; accepted=np.array([r[label]['eligible'] for r in d['delivery_detail']]);
        entry['data_delivery']={r:dict(requested=int(m.sum()),valid=int((m&accepted).sum()),dose=[float(np.median([row[label]['dose'] for row,keep in zip(d['delivery_detail'],m&accepted) if keep]))] if (m&accepted).any() else [],
            feature_mae_median=np.median([row[label]['feature_mae'] for row,keep in zip(d['delivery_detail'],m&accepted) if keep],axis=0).tolist() if (m&accepted).any() else []) for r,m in [(r,roles==r) for r in ROLES[1:]]}
        for a in ('0.05','0.01'):
            entry[a]={}
            data={seed:{arm:unpack(seed,arm,a,label) for arm in HEADS} for seed in seeds}
            for r in ROLES:
                by={}; rr=roles==r if r!='all' else np.ones(len(roles),bool)
                for mode in ('requested','accepted','clean_margin_matched','clean_margin_near'):
                    est={}; masks=[]; contrasts=[]; directional=[]
                    for seed,obj in data.items():
                        b,p,dist,drift=obj['i1d1']; j,q,dist_c,drift_c=obj['i1d0']
                        equal_boundary=(b==j)&(abs(dist-dist_c)<=c['margin_iqr_gap']); m=rr.copy()
                        if mode!='requested': m&=accepted
                        if mode.startswith('clean_margin'): m&=equal_boundary
                        if mode=='clean_margin_near': m&=(dist<=.5)&(dist_c<=.5)
                        d1=p.astype(int)-b.astype(int); d0=q.astype(int)-j.astype(int)
                        contrast=100*(abs(d1)-abs(d0)); transport=100*(d1-d0)
                        est[seed]=dict(contrast_pp=estimated(w,contrast,m),positive_rate_change_contrast_pp=estimated(w,transport,m),
                            snn=dict(total_flips=int((m&(d1!=0)).sum()),negative_to_positive=int((m&(d1>0)).sum()),positive_to_negative=int((m&(d1<0)).sum()),
                                     positive_rate_change_pp=estimated(w,100*d1,m),median_clean_margin_iqr=float(np.median(dist[m])) if m.any() else None),
                            continuous=dict(total_flips=int((m&(d0!=0)).sum()),negative_to_positive=int((m&(d0>0)).sum()),positive_to_negative=int((m&(d0<0)).sum()),
                                     positive_rate_change_pp=estimated(w,100*d0,m),median_clean_margin_iqr=float(np.median(dist_c[m])) if m.any() else None))
                        contrasts.append(contrast); masks.append(m); directional.append(transport)
                    by[mode]=dict(seeds=est,mean_seed_flip_difference_pp=average_seed(w,contrasts,masks),mean_seed_positive_rate_change_difference_pp=average_seed(w,directional,masks))
                entry[a][r]=by
        trace={}; entry['mechanism']=trace
        for seed in seeds:
            x={arm:{k:np.array(v) for k,v in d['trace'][seed][arm][label].items()} for arm in HEADS}
            t=x['i1d1']; u=x['i1d0']; mask=accepted; r=trace[seed]={}
            for stage in ['projected','potential_delta','fusion',*[f'block{i}' for i in range(1,9)],'readout']:
                r[stage]=dict(snn_median=float(np.median(t[stage][mask])) if mask.any() else None,
                    continuous_median=float(np.median(u[stage][mask])) if mask.any() else None,mean_excess=estimated(w,t[stage]-u[stage],mask))
            r['LIF']=dict(snn={k:estimated(w,t[k],mask) for k in ('margin_mean','near_fraction','cross_fraction','cross_near','cross_far')},
                continuous_reference={k:estimated(w,u[k],mask) for k in ('margin_mean','near_fraction','cross_fraction','cross_near','cross_far')},
                snn_near_minus_far=estimated(w,t['cross_near']-t['cross_far'],mask))
            b,p,ds,ys=unpack(seed,'i1d1','0.05',label); j,q,dc,yc=unpack(seed,'i1d0','0.05',label)
            matching=mask&(b==j)&(abs(ds-dc)<=c['margin_iqr_gap']);
            # Compare standardized logit changes and the cross-fraction association at clip level.
            r['IQR_scaled_excess']=estimated(w,ys-yc,mask);r['IQR_scaled_excess_matched']=estimated(w,ys-yc,matching)
            r['cross_fraction_logit_abs_delta_pearson']=float(np.corrcoef(t['cross_fraction'][matching],ys[matching])[0,1]) if matching.sum()>=3 and np.std(t['cross_fraction'][matching]) and np.std(ys[matching]) else None
    return dict(stage=d['stage'],ancestors=n,elapsed_seconds=d['elapsed_seconds'],zero_phase=d['zero_phase'],delivery=d['delivery'],result=out)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('run',type=Path); p.add_argument('output',type=Path); p.add_argument('commit'); a=p.parse_args()
    cfg=json.loads(a.config.read_text()); receipt=json.loads((a.run/'summary.json').read_text()); path=a.run/'detail.json'
    if not receipt['zero_phase']['passed'] or not receipt['delivery']['checks_pass'] or receipt['detail_sha256']!=digest(path) or receipt['config_sha256']!=digest(a.config):
        raise ValueError('Unexpected assay delivery or provenance')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        json.dump(dict(analysis_commit=a.commit,run_code_commit=receipt['code_commit'],config_sha256=receipt['config_sha256'],cloud_root=str(a.run.resolve()),
          detail_sha256=receipt['detail_sha256'],**compute(json.loads(path.read_text()),cfg)),f,allow_nan=False,separators=(',',':')); f.write('\n')


if __name__=='__main__': main()
