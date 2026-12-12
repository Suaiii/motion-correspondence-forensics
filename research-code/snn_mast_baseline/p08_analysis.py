"""Compare development scores on shared bootstrap draws of held-out ancestors."""
import json
from pathlib import Path

import numpy as np

from p08_followup import write_json
from p08_learning import GROUPS
from paired_head_auc import auc_plan, weighted_auc
from run import digest
from summarize_r016_cache_fix import frozen_cut, interval


def estimates(values):
    return dict(point=float(values[0]), ci95=interval(values[1:]))


def summarize(config, data, out, provenance, *, localization=False):
    rows = data['rows']
    ix = np.array([i for i,r in enumerate(rows) if r['split']=='development_test'])
    roles = np.array([rows[i]['generator'] or 'real' for i in ix])
    fake = roles != 'real'
    ancestors, index = np.unique([rows[i]['ancestor_id'] for i in ix],return_inverse=True)
    n = len(ancestors)
    rng = np.random.default_rng(config['bootstrap_seed'])
    weights = np.vstack((np.ones(n,dtype=int),rng.multinomial(n,np.full(n,1/n),size=config['bootstrap_draws'])))
    weights_float = weights.astype(float)

    def rate(values, mask):
        counts = np.bincount(index[mask],weights=values[mask],minlength=n)
        return weights_float @ counts / mask.sum()

    def aucs(values):
        results = {}
        for group in GROUPS:
            keep = ~fake | (roles==group)
            plan = auc_plan(values[keep],fake[keep],index[keep])
            results[group] = np.concatenate([weighted_auc(plan,w) for w in np.array_split(weights,20)])
        results['macro'] = np.mean(list(results.values()),axis=0)
        return results

    gate = json.loads((Path(config['views']['exact']['path']).parent.parent/'p0_admission.json').read_text())
    probe = gate['compared_shortcut_auroc']
    if gate['cache_sha256'] != config['views']['exact']['sha256'] or not np.isclose(
            probe,max(p['macro_auroc'] for p in gate['shortcuts']),atol=1e-12,rtol=0):
        raise ValueError('P0.7 probe is not the same cohort and macro denominator')
    result, samples = {}, {}
    for seed in config['seeds']:
        arms = config['arms'] + (['input_lif_ema'] if localization and seed==17 else [])
        result[str(seed)] = {}
        for arm in arms:
            result[str(seed)][arm] = {}
            for update in config['checkpoints']:
                folder=out/'curves'/f'seed{seed}'/arm/f'update{update}'
                receipt=json.loads((folder/'receipt.json').read_text())
                if (receipt['seed']!=seed or receipt['arm']!=arm or receipt['update']!=update or
                        receipt['config_sha256']!=provenance['config_sha256'] or
                        digest(folder/'scores.npz')!=receipt['scores_sha256']):
                    raise ValueError(f'Invalid score provenance: {folder}')
                with np.load(folder/'scores.npz') as values:
                    if not np.array_equal(ix,values['dev_indices']):
                        raise ValueError(f'Score identities changed: {folder}')
                    exact, prior, cal = map(lambda k: values[k].astype(float),('exact','prior','calibration'))
                    shuffle = values['shuffled'].astype(float) if 'shuffled' in values else None
                if len(cal)!=400 or any(len(s)!=len(ix) or not np.isfinite(s).all() for s in (exact,prior)):
                    raise ValueError(f'Bad evaluation denominators or scores: {folder}')
                a,b = aucs(exact),aucs(prior)
                c = aucs(shuffle) if shuffle is not None else None
                drift=prior-exact
                entry=dict(receipt=receipt, exact={k:estimates(v) for k,v in a.items()},
                           prior={k:estimates(v) for k,v in b.items()},
                           prior_minus_exact_auroc={k:estimates(b[k]-a[k]) for k in a},
                           shuffled={k:estimates(v) for k,v in c.items()} if c else None,
                           order_drop={k:estimates(a[k]-c[k]) for k in a} if c else None,
                           drift={'signed_mean':estimates(rate(drift,np.ones(len(ix),dtype=bool))),
                                  'absolute_mean':estimates(rate(abs(drift),np.ones(len(ix),dtype=bool))),
                                  'abs_p50_p95_p99':np.quantile(abs(drift),[.5,.95,.99]).tolist()},
                           working_points={}, cloud_path=str(folder))
                masks={'fpr':~fake,'recall':fake, **{f'recall_{g}':roles==g for g in GROUPS}}
                for alpha in (.01,.05):
                    threshold=frozen_cut(cal,alpha)
                    x,y=exact>threshold,prior>threshold
                    rates={}
                    for k, mask in masks.items():
                        xx,yy=rate(x,mask),rate(y,mask)
                        rates[k]=dict(exact=estimates(xx),prior=estimates(yy),prior_minus_exact=estimates(yy-xx),
                                      flips=int(((x!=y)&mask).sum()),
                                      positive_to_negative=int((x&~y&mask).sum()),
                                      negative_to_positive=int((~x&y&mask).sum()))
                    entry['working_points'][str(alpha)]=dict(threshold=float(threshold),
                         calibration_fpr=float((cal>threshold).mean()),metrics=rates)
                result[str(seed)][arm][str(update)]=entry
                samples[seed,arm,update]=(a,b,c)

    pooled={}
    for update in config['checkpoints']:
        per_arm={}
        for arm in config['arms']:
            curves=[samples[seed,arm,update][0]['macro'] for seed in config['seeds']]
            a=np.stack(curves)
            per_arm[arm]=dict(exact=estimates(a.mean(0)), seed_sample_sd=float(a[:,0].std(ddof=1)))
        contrasts={}
        for a,b in [('i1d1','statistics'),('i1d1','i1d0'),('i1d0','statistics')]:
            z=np.stack([samples[s,a,update][0]['macro']-samples[s,b,update][0]['macro'] for s in config['seeds']])
            contrasts[f'{a}_minus_{b}']=dict(mean=estimates(z.mean(0)),
                seed_points=z[:,0].tolist(),seed_sample_sd=float(z[:,0].std(ddof=1)))
        for arm in ('i1d1','i1d0','statistics'):
            x=np.stack([samples[s,arm,update][0]['macro']-samples[s,arm,update][2]['macro'] for s in config['seeds']])
            contrasts[f'{arm}_order_drop']=dict(mean=estimates(x.mean(0)),seed_points=x[:,0].tolist())
        pooled[str(update)]=dict(arms=per_arm,contrasts=contrasts)
    last=config['checkpoints'][-1]
    score=pooled[str(last)]['arms']['i1d1']['exact']['point']
    change=np.mean([samples[s,'i1d1',last][0]['macro']-samples[s,'i1d1',306][0]['macro'] for s in config['seeds']],axis=0)
    narrowing=np.mean([(samples[s,'i1d1',last][0]['macro']-samples[s,'i1d0',last][0]['macro'])-
                      (samples[s,'i1d1',100][0]['macro']-samples[s,'i1d0',100][0]['macro']) for s in config['seeds']],axis=0)
    payload=dict(**provenance, bootstrap_draws=config['bootstrap_draws'],
                 interval_scope='1,000 evaluation ancestors, frozen calibration thresholds, specified seeds fixed; seed SD reported separately',
                 probe_macro=probe,mean_i1d1_minus_probe=score-probe,run_blockless=score<probe,per_seed=result,pooled=pooled,
                 i1d1_918_minus_306=estimates(change),discrete_gap_918_minus_100=estimates(narrowing))
    if localization:
        payload['blockless_minus_full']={str(u):estimates(samples[17,'input_lif_ema',u][0]['macro']-
                                                 samples[17,'i1d1',u][0]['macro']) for u in config['checkpoints']}
    write_json(out/('final_summary.json' if localization else 'curves_summary.json'),payload)
    return payload
