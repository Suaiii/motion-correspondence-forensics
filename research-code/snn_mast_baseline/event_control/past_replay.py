"""Recompute all logits, calls, rankings and paired rescue counts without the fit or eval classes."""
import csv
import hashlib
from pathlib import Path
import json
import sys
import numpy as np


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main(root,cfg,diag):
    ctrl = root/cfg['control']
    study = ctrl/cfg['run']
    path = study/'gpu_events'
    assert sha(path/'receipt.json')==diag['parent'] and sha(study/'eval/result.json')==diag['result']
    docs = json.loads((path/'receipt.json').read_bytes())
    result = json.loads((study/'eval/result.json').read_bytes())
    csvpath = study/'eval/scores.csv'
    assert sha(csvpath)==result['scores'] and sha(ctrl/cfg['anchor'])==cfg['anchor_sha']
    files = {**docs['files'],'scores.npz':docs['scores'],'models.npz':docs['models']}
    assert all(sha(path/f)==seal for f,seal in files.items())
    t = list(csv.DictReader(csvpath.open()))
    prior = np.load(ctrl/cfg['anchor'])
    new = np.load(path/'scores.npz')
    models = np.load(path/'models.npz')
    logit_max = 0.
    logit_n = 0
    for v,idx in [('clean','ids'),('crf32','cids')]:
        assert np.array_equal(new[idx],prior[idx])
        for name in sorted(docs['files']):
            if not name.startswith(v+'_'):
                continue
            suffix = Path(name).stem.split('_',1)[1]
            with np.load(path/name) as pack:
                assert np.array_equal(pack['ids'],prior[idx])
                for k in docs['runs']:
                    if not k.endswith('_'+suffix):
                        continue
                    mode = k.rsplit('_',2)[0]
                    x = pack[mode[-1]]
                    b = models[k+'_beta']
                    z = (x-models[k+'_mu'])/models[k+'_sd']
                    y = (z*b[:-1]).sum(axis=1)+b[-1]
                    if not mode.startswith('solo'):
                        y += prior[mode[0]+'_P6_'+v]
                    err = abs(y-new[k+'_'+v]).max()
                    assert err < 1e-9
                    logit_n += len(y)
                    logit_max = max(logit_max,float(err))
    assert logit_n==27*(23557+10544)
    print('logit replay',logit_n,logit_max,flush=True)
    labels = {z['sample_id']:z for z in map(json.loads,(root/cfg['base']/'cohort.jsonl').read_text().splitlines())}
    names = result['sources']+['kinetics400','pika']
    roster = {k:sorted([i for i,q in labels.items() if q['split']=='development_test' and
                        (q['generator'] or q['real_source'])==k]) for k in names}
    cal = sorted(i for i,z in labels.items() if z['split']=='calibration')
    ids = sum([roster[g] for g in names],[])
    assert [len(roster[k]) for k in names]==result['n']+[2000,1000] and len(cal)==1000
    split = np.cumsum(result['n']+[2000])
    real = slice(6876,8876)
    lookup = {i:q['motion'] for q in json.loads((root/'snn_event_next_20261226_v1/p0/inventory1/subjects.json').read_bytes()) for i in [q['id']]}
    low = np.array([lookup[i] for i in ids[real]]).argsort()[:200]
    ix = {}
    for view,key,target in [('cal','ids',cal),('clean','ids',ids),('crf32','cids',ids)]:
        indices = {i:j for j,i in enumerate(new[key])}
        ix[view] = np.array([indices[i] for i in target])
    hit = {}
    err = 0.
    for q in t:
        tag,view = q['model'],q['view']
        matrix = prior if tag.endswith('P6') else new
        cut = np.partition(matrix[tag+'_clean'][ix['cal']],949)[949]
        score = matrix[tag+'_'+view][ix[view]]
        pos = score>cut
        hit[tag,view] = pos[:8876]
        groups = np.split(pos,split)
        frac = [g.mean() for g in groups]
        truth = score[real]
        equal = np.partition(truth,1900)[1900]
        portion = (100-(truth>equal).sum())/(truth==equal).sum()
        target = (score>equal).astype(float)+portion*(score==equal)
        u = 0.
        for g in np.split(score,split)[:9]:
            d = g[:,None]-truth[None,:]
            u += ((d>0).mean()+.5*(d==0).mean())/9
        probes = dict(cut=cut,macro_recall=np.mean(frac[:9]),low_fpr=pos[real][low].mean(),
                      equal_recall=np.mean([x.mean() for x in np.split(target,split)[:9]]),
                      macro_auc=u,fpr=frac[9],pika=frac[10],**dict(zip(names[:9],frac[:9],strict=True)))
        err = max(err,max(abs(float(q[k])-value) for k,value in probes.items()))
    assert len(hit)==len(t)==58 and err<1e-12
    d0,d1 = [hit['D_P6',v] for v in ('clean','crf32')]
    joint = ~(d0|d1|hit['F_P6','clean']|hit['F_P6','crf32'])
    def count(mask):
        return [int(mask[:6876].sum()),int(mask[6876:].sum())]
    assert count(joint)==[2462,1848]
    out = {}
    for k,sel in [('old_missed_both',~d0&~d1),('old_new_miss',d0&~d1),('joint',joint),('old_hit',d1)]:
        items = []
        for seed in cfg['seeds']:
            m,h,s = [hit[f'D+D_{v}_{seed}','crf32'] for v in 'MHS']
            o = hit[f'D+D_M_{seed}','clean']
            items.append({tag:count(sel&mask) for tag,mask in dict(M=m,H=h,S=s,M_both=m&o,
                          M_only=m&~h&~s,all_three=m&h&s,M_loss=~m,H_loss=~h,S_loss=~s).items()})
        out[k] = dict(n=count(sel),by_seed=items,mean={t:np.mean([r[t] for r in items],0).tolist() for t in items[0]})
    receipt = dict(commit=Path('commit.txt').read_text().strip(),script=sha(Path(__file__)),
                   parent=diag['parent'],result=diag['result'],logits=logit_n,logit_max=logit_max,
                   csv_rows=len(t),fields=len(probes),max_error=float(err),counts=['fake','real'],groups=out)
    with Path('replay.json').open('x') as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write('\n')
    print('complete',sha(Path('replay.json')))


if __name__=='__main__':
    main(Path(sys.argv[1]),*[json.loads(Path(k).read_bytes()) for k in sys.argv[2:]])
