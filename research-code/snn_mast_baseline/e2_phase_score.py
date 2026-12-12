"""Frozen scoring and paired ancestor intervals for E2 phase paths."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from e2_phase import ARMS, ROLES
from paired_head_auc import auc_plan, weighted_auc
from p08_learning import predict, get_features
from summarize_r016_cache_fix import frozen_cut, interval


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


@torch.inference_mode()
def evaluate(cfg, data, ids, features, models, supported, out):
    lookup = {r['sample_id']: i for i,r in enumerate(data['rows'])}
    indices = np.array([lookup[i] for i in ids])
    rows = [data['rows'][i] for i in indices]
    ancestors = np.array([r['ancestor_id'] for r in rows]); roles = np.array([r['generator'] or 'real' for r in rows])
    dev = np.array([i for i,r in enumerate(data['rows']) if r['split']=='development_test'])
    positions = np.searchsorted(dev,indices)
    if not np.array_equal(dev[positions],indices): raise ValueError('score split leakage')
    changes = {k:{g:int((~(v[:,0]==v[:,1]).flatten(1).all(1).numpy() & (roles==g)).sum()) for g in ROLES}
               for k,v in features.items()}
    predictions, calibrations, checkpoints = {}, {}, {}
    for seed, arms in models.items():
        predictions[seed], calibrations[seed], checkpoints[seed] = {}, {}, {}
        for arm in ARMS:
            model,cal,old,dev_order,sha=arms[arm]
            if not np.array_equal(dev_order,dev): raise ValueError('frozen score identity mismatch')
            views=[]
            for phase in range(2):
                x=get_features(arm,{k:v[:,phase] for k,v in features.items()})
                views.append(torch.cat([predict(arm,model,b.cuda())[0].cpu() for b in x.split(8)]).numpy())
            predictions[seed][arm]=np.stack([old[positions],*views],axis=1).astype(float)
            calibrations[seed][arm]=cal
            checkpoints[seed][arm]=sha
        for arm in ('i1d1','i1d0'):
            predictions[seed]['semantic+'+arm]=(sigmoid(predictions[seed]['semantic'])+sigmoid(predictions[seed][arm]))/2
            calibrations[seed]['semantic+'+arm]=(sigmoid(calibrations[seed]['semantic'])+sigmoid(calibrations[seed][arm]))/2
    np.savez_compressed(out/'scores.npz',indices=indices,**{f'{seed}_{arm}':s for seed,heads in predictions.items() for arm,s in heads.items()})

    def summarize(keep):
        names, blocks=np.unique(ancestors[keep],return_inverse=True)
        if len(names)<2: return None
        n=len(names); rng=np.random.default_rng(cfg['bootstrap_seed'])
        weights=np.vstack([np.ones(n,dtype=int),rng.multinomial(n,np.full(n,1/n),size=cfg['bootstrap_draws'])])
        rr=roles[keep]; fake=rr!='real'
        if not all((rr==g).sum()==n for g in ROLES): raise ValueError('incomplete paired cohort')
        mask={'fpr':~fake,**{f'recall_{g}':rr==g for g in ROLES[1:]}}
        def rate(values,select):
            return weights.astype(float)@np.bincount(blocks[select],weights=values[select],minlength=n)/select.sum()
        def estimate(x): return {'point':float(x[0]),'paired_95':interval(x[1:])}
        heads={}
        for seed, arms in predictions.items():
            heads[seed]={}
            for arm, full in arms.items():
                score=full[keep]; cal=calibrations[seed][arm]
                if not np.isfinite(score).all() or not np.isfinite(cal).all(): raise ValueError('nonfinite score')
                auc={}
                for g in ROLES[1:]:
                    k=~fake|(rr==g)
                    auc[g]=np.stack([np.concatenate([weighted_auc(auc_plan(s[k],fake[k],blocks[k]),w) for w in np.array_split(weights,10)]) for s in score.T])
                auc['macro']=np.mean(list(auc.values()),axis=0)
                item={'auc':{g:[estimate(x) for x in v] for g,v in auc.items()},
                      'phase_auc_delta':{g:estimate(v[2]-v[1]) for g,v in auc.items()},
                      'phase_score_drift_by_role':{g:estimate(rate(abs(score[:,2]-score[:,1]),rr==g)) for g in ROLES},'thresholds':{}}
                for alpha in (.05,.01):
                    cut=frozen_cut(cal,alpha); decision=score>cut
                    result={}
                    for label,m in mask.items():
                        vals=[rate(v,m) for v in decision.T]
                        result[label]=dict(paths=[estimate(x) for x in vals],phase_delta=estimate(vals[2]-vals[1]),
                            phase_flips=int(((decision[:,1]!=decision[:,2])&m).sum()),
                            phase_neg_to_pos=int((~decision[:,1]&decision[:,2]&m).sum()),
                            phase_pos_to_neg=int((decision[:,1]&~decision[:,2]&m).sum()))
                    item['thresholds'][str(alpha)]={'frozen_threshold':float(cut),'metrics':result}
                heads[seed][arm]=item
        return {'ancestors':n,'heads':heads}
    return dict(path_order=['archived_exact','same_pipeline_phase_control','same_pipeline_phase_shift'],
                calibration='400 original exact-grid reals, scores and thresholds frozen',checkpoint_hashes=checkpoints,
                baseline_replay_max_delta={seed:{arm:float(abs(v[:,1]-v[:,0]).max()) for arm,v in heads.items()}
                                           for seed,heads in predictions.items()},
                changed_features=changes, by_role=dict(Counter(roles)), all_complete=summarize(np.ones(len(indices),bool)),
                support_subset=summarize(np.isin(ancestors,supported)))
