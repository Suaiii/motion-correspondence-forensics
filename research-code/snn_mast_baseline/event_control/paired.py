"""Independent population, checkpoint, operating-point and paired-error reconstruction."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

import numpy as np
import torch
from material import CONFIG, DATA, ROOT, DEV, CLEAN, check, free, load_material, name, pin, read, sha, snapshot, strata
from rates import REAL, HELD, SOURCES, cutoffs, evaluate

MODELS = [*CONFIG['primary'],*CONFIG['full_continuous'],*CONFIG['dense_reference']]
SEEDS = CONFIG['seeds']
VIEWS = CONFIG['views']
REF = ROOT/'eval/refs/refs.npz'
REF_HASH = 'b4bc713ca5beba13f15debffb9948a2a1a6b1f964099671144a4ed7f9c456caa'
TRAIN = ROOT/'train'
HEADS = ('semantic','statistics')
SLICES = ('clean','crf32','scale320','scale480','clean_crf32','clean_scale')
NUMERIC = ('recall','auc','eq','fpr','seen','worst_recall','mixed','ten','no_sora','recall1','fpr1')


def subsets(rows):
    cal = sorted(s for s,x in rows.items() if x['split']=='calibration')
    dev = sorted(s for s,x in rows.items() if x['split']==DEV)
    paid = [s for s in dev if not ((rows[s]['width'] | rows[s]['height']) % 2)]
    panel = []
    for source in SOURCES:
        population = [s for s in dev if name(rows[s])==source]
        by_hash = lambda s: sha256(('evt1:fmt:'+s).encode()).digest()
        panel.extend(sorted(population,key=by_hash)[:512 if source==REAL else 64])
    check(list(map(len,[cal,dev,paid,panel]))==[1000,10557,10544,1208], 'actual populations')
    check({name(rows[s]) for s in set(dev)-set(paid)}=={'WildScrape'}, 'main populations changed')
    return dict(clean=dev,clean_crf32=paid,crf32=paid,scale320=sorted(panel),scale480=sorted(panel),
                clean_scale=sorted(panel),calibration=cal)


def reference_scores(data, model):
    a = data['video'].numpy().astype('float64')
    b = data['residual'].numpy().reshape(len(a),8,7,196)
    stats = np.concatenate((b.mean(-1,dtype=np.float64),b.std(-1,dtype=np.float64)),axis=-1)
    out = {}
    for k,f in (('semantic',a),('statistics',stats.reshape(len(a),112))):
        m = model[k]
        normalized = (f-m['mean']) / m['scale']
        w = np.array(m['weights_bias'])
        value = np.sum(normalized*w[:-1],axis=1)+w[-1]
        check(np.isfinite(value).all(),'reference scores')
        out[k] = value
    return out


def load_refs(rows, data, sets, views):
    meta = read(REF.with_suffix('.json'))
    check(meta['verified'] and meta['clean_sha256']==CLEAN and meta['sha256']==REF_HASH==sha(REF),
          'reference release')
    refs, views_sealed = {}, {}
    for v in views:
        seal = read(DATA/(v+'.ready.json'))
        check(seal['verified'] and seal['view']==v,'cache identity')
        views_sealed[v] = seal['sha256']
        if v=='clean':
            pack = data
        else:
            check(sha(DATA/(v+'.pt'))==seal['sha256'] and seal['clean_sha256']==CLEAN,'cache digest')
            pack = torch.load(DATA/(v+'.pt'),weights_only=True,map_location='cpu',mmap=True)
        ids = [x['sample_id'] for x in pack['rows']]
        check(len(ids)==len(set(ids))==seal['n'] and set(ids)==set(rows if v=='clean' else sets[v]),v)
        for sid,x in zip(ids,pack['rows']):
            check(x['condition']==v and all(rows[sid][k]==x[k] for k in (
                'expected_sha256','ancestor_id','label','split','native_pts','generator','real_source')),v+' row')
        scores = reference_scores(pack,meta['model'])
        if v=='clean':
            with np.load(REF,allow_pickle=False) as z:
                check(z['sample_id'].tolist()==ids,'reference pairing')
                for k in HEADS:
                    check(np.max(np.abs(z[k+'_logit']-scores[k]))<1e-8, 'reference replay')
                    scores[k] = z[k+'_logit']
        refs[v] = {k:dict(zip(ids,x)) for k,x in scores.items()}
    return refs,views_sealed


def endpoint(s, arm, views, seals, sets):
    folder = TRAIN/f'seed{s}'/arm
    train = read(folder/'trained.json')
    identity = read(folder/'identity.json')
    marker = read(folder/'latest.json')
    version = read(TRAIN/('control-version.json' if arm=='AN' else 'a-version.json'))
    check(all(train[k]==v for k,v in marker.items()) and train['identity']==identity and
          train['verified'] and train['steps']==1880 and train['visits']==120000 and train['tails']==10
          and train['state_sha256']!=identity['initial'] and sha(folder/train['file'])==train['sha256'],
          'training endpoint mismatch')
    check(identity['clean_sha256']==CLEAN and identity['seed']==s and identity['arm']==arm and
          all(identity[k]==v for k,v in version.items()),'wrong training identity')
    paired = read(folder.parent/'a-pairing.json')
    check(identity['epoch_order']==paired['epoch_order'] and (arm=='AN' or identity['initial']==paired['initial']),
          'unpaired training')
    scores = {}
    for view in views:
        m = read(folder/(view+'.ready.json'))
        path = folder/(view+'.npz')
        check(m['arm']==arm and m['seed']==s and m['view']==view and m['verified']
              and m['cache_sha256']==seals[view] and m['clean_sha256']==CLEAN
              and m['checkpoint_sha256']==train['sha256'] and m['state_sha256']==train['state_sha256']
              and m['steps']==1880 and m['sha256']==sha(path) and m['commit']==identity['commit'],'scores')
        with np.load(path,allow_pickle=False) as z:
            ids, val = z['sample_id'].tolist(), z['logit'].astype(np.float64)
            chosen = sets[view]+(sets['calibration'] if view=='clean' else [])
            check(len(ids)==m['n']==len(val)==len(chosen) and set(ids)==set(chosen) and np.isfinite(val).all(),
                  'ID population')
            scores[view] = dict(zip(ids,val))
    return scores,dict(train_s=train['train_seconds'],elapsed_s=train['last_session_s'],n=train['visits'],
                       speed=train['examples_per_sec'],commit=identity['commit'],sha256=train['sha256'])


def take(mapping,ids):
    return np.fromiter((mapping[s] for s in ids),float,len(ids))


def grouped(pred, labels):
    return {k:dict(n=int(np.sum(labels==k)), **{f:int(x[labels==k].sum()) for f,x in pred.items()})
            for k in SOURCES}


def analyze(rows, sets, refs, scores, views):
    cal = sets['calibration']
    s, t = take(refs['clean']['semantic'],cal), take(scores['clean'],cal)
    def fusion(a,b):
        return .5*((a-s.mean())/max(s.std(),1e-6)+(b-t.mean())/max(t.std(),1e-6))
    thresholds = dict(semantic=cutoffs(s),raw=cutoffs(t),fusion=cutoffs(fusion(s,t)))
    result = {}
    for panel in SLICES:
        v = 'clean' if panel.startswith('clean') else panel
        if v not in views or (panel=='clean_crf32' and 'crf32' not in views) or (
                panel=='clean_scale' and 'scale320' not in views):
            continue
        ids = sets[panel]
        labels = np.array([name(rows[i]) for i in ids])
        y = labels!=REAL
        a = take(refs[v]['semantic'],ids)
        b = take(scores[v],ids)
        z = fusion(a,b)
        sm, tm, fm = (m>thresholds[k][0] for m,k in zip((a,b,z),('semantic','raw','fusion')))
        box = dict(raw=evaluate(b,labels,thresholds['raw']),fusion=evaluate(z,labels,thresholds['fusion']))
        box['complement'] = grouped(dict(semantic_only=(sm==y)&(tm!=y),temporal_only=(tm==y)&(sm!=y),
            both_wrong=(sm!=y)&(tm!=y),fusion_rescued=(sm!=y)&(fm==y),
            fusion_lost=(sm==y)&(fm!=y),fusion_new_error=(sm==y)&(tm==y)&(fm!=y)),labels)
        if v!='clean':
            left, right = take(refs['clean']['semantic'],ids), take(scores['clean'],ids)
            box['transitions'] = {}
            for k, before, pred in (('raw',right,tm),('fusion',fusion(left,right),fm)):
                good = (before>thresholds[k][0])==y
                now = pred==y
                box['transitions'][k] = grouped(dict(both=good&now,lost=good&~now,
                                                     corrected=~good&now,missed=~good&~now),labels)
        result[panel] = box
    return result


def references(rows, sets, refs, views):
    out = {}
    for panel in SLICES:
        v = 'clean' if panel.startswith('clean') else panel
        if v not in views or (panel=='clean_crf32' and 'crf32' not in views) or (
                panel=='clean_scale' and 'scale320' not in views):
            continue
        out[panel] = {}
        labels = np.array([name(rows[i]) for i in sets[panel]])
        for key in HEADS:
            x = take(refs[v][key],sets[panel])
            cuts = cutoffs(take(refs['clean'][key],sets['calibration']))
            out[panel][key] = evaluate(x,labels,cuts)
    return out


def group_report(mapping, rows, sets, views):
    out = {}
    slices = list(strata(rows))
    for m,x in mapping.items():
        cuts = cutoffs(take(x['clean'],sets['calibration']))
        for v in views:
            values = x[v]
            allowed = set(sets[v])
            out[m+'/'+v] = {
                code+'/'+field:[len(z),int(np.sum(take(values,z)>cuts[0]))]
                for code,field,ids in slices if (z:=[i for i in ids if i in allowed])
            }
    return out


def joint_hits(sets,rows,mapping):
    out = {}
    for s in SEEDS:
        for a,b in (('TD','SD'),('TD','OD'),('TC','SC'),('TF','SF'),('TD','TC'),('TD','TF'),('TD','AN')):
            if any(f'{s}/{arm}' not in mapping for arm in (a,b)):
                continue
            x,y = (mapping[f'{s}/{arm}'] for arm in (a,b))
            cuts = [cutoffs(take(z['clean'],sets['calibration']))[0] for z in (x,y)]
            ids = sets['crf32']
            hit = [take(z['clean'],ids)>cut for z,cut in zip((x,y),cuts)]
            valid = hit[0]&hit[1]
            xx, yy = [take(z['crf32'],ids)>cut for z,cut in zip((x,y),cuts)]
            labels = np.array([name(rows[i]) for i in ids])
            out[f'{s}/{a}-{b}'] = {k:p for k,p in grouped({a:xx[valid],b:yy[valid]},labels[valid]).items() if k!=REAL}
    return out


def run(stage):
    torch.set_num_threads(2)
    version = snapshot()
    rows, data = load_material()
    sets = subsets(rows)
    views = VIEWS if stage in ('paired','references','full') else ['clean']
    refs, hashes = load_refs(rows,data,sets,views)
    ref_results = references(rows,sets,refs,views)
    check(ref_results['clean']==read(ROOT/'control/references.json')['results'],'CPU references mismatch')
    seeds = [17] if stage=='first' else SEEDS
    arms = dict(first=MODELS[:6],clean=MODELS[:8],paired=MODELS[:8],references=[],original=[],full=MODELS)[stage]
    mapping = {k:{v:refs[v][k] for v in views} for k in HEADS}
    cells = {}
    resources = {}
    for seed in seeds:
        for arm in arms:
            key = f'{seed}/{arm}'
            values, training = endpoint(seed,arm,views,hashes,sets)
            cells[key] = analyze(rows,sets,refs,values,views)
            resources[key] = training
            mapping[key] = values
    summary = {}
    for panel in ref_results:
        summary[panel] = {}
        for arm in arms:
            summary[panel][arm] = {}
            for kind in ('raw','fusion'):
                r = [cells[f'{s}/{arm}'][panel][kind] for s in seeds]
                head = {k:float(np.mean([x[k] for x in r])) for k in NUMERIC}
                head['source'] = {c:float(np.mean([x['source'][c]['rate'] for x in r])) for c in SOURCES}
                head['lowest_source'] = min(HELD,key=head['source'].get)
                head['min_mean_recall'] = head['source'][head['lowest_source']]
                summary[panel][arm][kind] = head
    dest = ROOT/'control'/stage
    dest.mkdir(exist_ok=True)
    files = dict(cells=cells, resources=resources, strata=group_report(mapping,rows,sets,views),
                 common=joint_hits(sets,rows,mapping) if 'crf32' in views else {},
                 means=summary,references=ref_results)
    sealed = {}
    for k,value in files.items():
        free(ROOT)
        path = dest/(k+'.json')
        pin(path,value)
        sealed[k] = sha(path)
    pin(dest/'receipt.json',dict(commit=version['commit'],checked=True,views=hashes,stage=stage,files=sealed,
                                 n_models=len(cells),seeds=seeds,arms=arms,reference_sha256=REF_HASH))
    for view in views:
        for arm in (*HEADS,*arms):
            r = ref_results[view][arm] if arm in HEADS else summary[view][arm]['raw']
            print(view,arm,*(round(r[k]*100,3) for k in ('recall','fpr','eq','auc','seen')))


if __name__=='__main__':
    run(sys.argv[1])
