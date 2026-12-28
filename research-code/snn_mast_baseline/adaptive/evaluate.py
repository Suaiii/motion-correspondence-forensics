"""Paired source/ancestor, calibration and seed inference on sealed final-epoch predictions."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np

from setup13 import (CELLS, CFG, DATA, ROOT, RUNS, SEEDS, T, VIEWS, check, folder, free,
                     provenance, read, sha, write)
from bottleneck_audit import Panel, SOURCES, REAL, verified
from bottleneck_review import Draws, point, summary

E = CFG['eval']
REFERENCES = CFG['screen']['replacement']['each_against']
METRICS = ('recall','recall','equal','fpr','fpr')


def verify_queue():
    queue = read(ROOT/'complete.json')
    check(queue['verified'] and queue['steps']==T['total_steps'] and queue['visits']==T['total_visits'] and
          queue['cache_receipt']==sha(DATA/'receipt.json') and queue['config_sha256']==provenance()['config_sha256']
          and [(t['seed'],t['cell']) for t in queue['endpoints']]==[(s,c) for s in SEEDS for c in CELLS], 'queue')
    training = []
    for row in queue['endpoints']:
        seed,cell = row['seed'],row['cell']
        loc = folder(seed,cell)
        last = json.loads(verified(loc/'trained.json',row['trained']).read_bytes())
        who = last['identity']
        check(who['seed']==seed and who['arm']==cell and who['commit']==queue['commit'] and
              who['cache_receipt']==queue['cache_receipt'] and last['verified'] and
              all(who[k]==v for k,v in queue['initialization'][str(seed)].items()), 'pair identity')
        epochs = json.loads(verified(loc/'epochs.json',last['epochs_sha']).read_bytes())
        check(last['steps']==T['steps'] and last['visits']==T['visits'] and last['tails']==len(epochs)==10 and
              [v['order'] for v in epochs]==who['epoch_order'] and last['sha256']==row['checkpoint']==sha(loc/last['file']),
              'terminal identity')
        end = epochs[-1]
        training.append(dict(seed=seed,cell=cell,seconds=last['train_seconds'],peak=last['peak_allocated'],
                             n=who['parameters'],model=last['state_sha256'],epochs=last['epochs_sha'],
                             step1=last['first_gradients'],loss=[v['mean_bce'] for v in epochs],
                             tau=end['tau'],v=end['v'],max_change=end['max_relative_change'],restore=last['restore'],
                             zero=end['valid_mean_zero_saturation_bins'][1],saturated=end['valid_mean_zero_saturation_bins'][2],
                             gate=end['gate_mean_lo_hi'],variance=end['logit_var'],
                             blocks=np.array(end['blocks_q_k_v_attn_hidden_mlp'])[:,[3,5]].tolist()))
    return queue,training


def cohort(panel):
    subjects = [json.loads(s) for s in (RUNS/CFG['input']['base']/'cohort.jsonl').read_text().splitlines()]
    def extra(name):
        return [r['sample_id'] for r in subjects if r['split']=='development_test' and r['label']==1 and r['generator']==name]
    pika,wild = extra('pika'),extra('WildScrape')
    check(len(pika)==E['heldout_pika'] and len(wild)==681 and
          Counter(panel.group[panel.fake])==E['source_counts'] and panel.low.sum()==E['low_motion_real'], 'scope')
    return pika,wild


def collect(panel,queue):
    pika, wild = cohort(panel)
    endpoints, table, points, calls = {},{},{},{}
    with np.load(verified(DATA/'anchors.npz',read(DATA/'receipt.json')['anchors']),allow_pickle=False) as a:
        for name in REFERENCES:
            endpoints[name] = [(a[k],a[name+'_'+v]) for k,v in zip(('ids','cids'),VIEWS,strict=True)]
    for row in queue['endpoints']:
        path = folder(row['seed'],row['cell'])/'scores.npz'
        with np.load(verified(path,row['scores']), allow_pickle=False) as a:
            endpoints[f"{row['cell']}_{row['seed']}"] = [(a[v+'_ids'],a[v]) for v in VIEWS]
    wild_pair = sorted(set(wild)&set(endpoints['D_P6'][1][0]))
    check(len(wild_pair)==668 and len(endpoints)==16, 'paired WildScrape')
    for key,views in endpoints.items():
        if key not in REFERENCES:
            check(set(views[0][0])==set(panel.cal+panel.dev+pika+wild) and
                  set(views[1][0])==set(panel.dev+pika+wild_pair),'prediction roster')
        cal = panel.align(*views[0],panel.cal)
        dev = np.stack([panel.align(*v,panel.dev) for v in views])
        table[key] = cal,dev
        rec, hit = point(panel,cal,dev)
        calls[key] = hit
        cut1 = np.sort(cal)[-E['secondary_rank_descending']]
        rec['cut1'] = float(cut1)
        for j,v in enumerate(VIEWS):
            q = rec[v]
            q['pika'] = float((panel.align(*views[j],pika)>rec['cut']).mean())
            q['wild_paired'] = float((panel.align(*views[j],wild_pair)>rec['cut']).mean())
            q['wild'] = float((panel.align(*views[j],wild if not j else wild_pair)>rec['cut']).mean())
            q['no_sora'] = float(np.mean([hit[j,panel.group==s].mean() for s in SOURCES if s!='Sora']))
            q['fpr1'] = float((dev[j,~panel.fake]>cut1).mean())
            q['recall1'] = float(np.mean([(dev[j,panel.group==s]>cut1).mean() for s in SOURCES]))
        points[key] = rec
    old = calls['D_P6']
    check(panel.counts(~old.any(0))[0]==2620 and panel.counts(old[0]&~old[1])[0]==951, 'D miss groups')
    return table,points,calls


def aggregate(panel,table,points,calls):
    draws = Draws(panel,E['rng'],E['draws'])
    sizes = np.array([E['source_counts'][s] for s in SOURCES])
    obs,bs,hits,src,stats = {},{},{},{},{}
    for name in [*CELLS,*REFERENCES]:
        names = [name+'_'+str(s) for s in SEEDS] if name in CELLS else [name]
        tag = names if name in CELLS else names*len(SEEDS)
        records = [[points[k][v] for v in VIEWS] for k in tag]
        obs[name] = np.array([[[r[f] for f in METRICS] for r in row] for row in records])
        hits[name] = np.stack([calls[k] for k in tag])
        src[name] = np.array([[r['hits'] for r in row] for row in records]).mean(0)/sizes
        fields = ['recall','equal','auc','fpr','low','pika','no_sora','wild','wild_paired','fpr1','recall1']
        stats[name] = {f:np.array([[r[f] for r in row] for row in records]).mean(0).tolist() for f in fields}
        stats[name].update(source=src[name].tolist(),tags=names)
        samples = [draws.resample(*table[k]) for k in names]
        bs[name] = samples[0] if len(samples)==1 else np.einsum('si,svmi->vmi',draws.seed,np.stack(samples))
        stats[name]['bounds'] = summary(obs[name].mean(0),bs[name])
        print('resampled',name,flush=True)
    return obs,bs,hits,src,stats


def exchanges(panel,hits):
    # Columns are individual clip counts, not nine-source macro statistics.
    old = hits['D_P6']
    out = {}
    for name,h in hits.items():
        def tally(a):
            return [panel.counts(row) for row in a]
        def compare(a,b):
            new = tally(a&~b)
            lost = tally(b&~a)
            return dict(added=new,lost=lost,net=np.subtract(new,lost).mean(0).tolist())
        def both(a):
            return a.all(1)
        raw = dict(clean=compare(h[:,0],old[:,0]),crf32=compare(h[:,1],old[:,1]),
                   both_detected=compare(both(h),both(old)),
                   both_correct=compare(both(h==panel.fake),both(old==panel.fake)),
                   crf_lost=tally(h[:,0]&~h[:,1]),crf_gained=tally(~h[:,0]&h[:,1]))
        for label,subset in [('old_missed_both',~old.any(1)),('old_only_missed_crf',old[:,0]&~old[:,1])]:
            raw[label] = dict(n=panel.counts(subset[0]),clean=tally(subset&h[:,0]),crf32=tally(subset&h[:,1]),
                              both=tally(subset&both(h)))
        if name in REFERENCES:
            # The constant baseline has no random seeds; only keep one copy in reports.
            for data in raw.values():
                if isinstance(data,list):
                    del data[1:]
                else:
                    for field in ('added','lost','clean','crf32','both'):
                        if field in data:
                            del data[field][1:]
        out[name] = raw
    return out


def evidence(report, ds, per_seed, key):
    rule = CFG['screen']['credible']
    leave = (ds.sum()-ds)/(len(ds)-1)
    check(np.isclose(ds.mean(),report[key]['fixed'][0]), 'macro balance')
    conditions = dict(fixed=report[key]['fixed'][1]>0, recalibration=report[key]['recalibrated'][1]>0,
                      equal=report[key]['equal'][0]>0, sources=int((ds>1e-12).sum())>=rule['min_positive_sources'],
                      seeds=int((per_seed>1e-12).sum())>=rule['min_positive_seeds'],leave_min=leave.min()>1e-12)
    return dict(passed=all(conditions.values()),checks={k:bool(v) for k,v in conditions.items()},
                source=ds.tolist(),per_seed=per_seed.tolist(),leave_min=float(leave.min()))


def compare(obs,bs,src,stats,exchange):
    contrasts, decisions = {},{}
    rules = CFG['screen']['constraints']
    anchors = CFG['screen']['replacement']
    pairs = {'G':('S13','C13'),'L_S':('S13','S13K'),'L_C':('C13','C13K'),
             'locked':('S13K','C13K')}
    for cell in ('S13','C13'):
        pairs.update({cell+' vs '+ref:(cell,ref) for ref in REFERENCES})
    for label,(new,base) in pairs.items():
        diff = obs[new]-obs[base]
        avg = diff.mean(0)
        source = src[new]-src[base]
        report = summary(avg,bs[new]-bs[base])
        report['credible'] = evidence(report,source[1],diff[:,1,0],'crf32')
        report['clean_source'] = source[0].tolist()
        report['clean_seed'] = diff[:,0,0].tolist()
        report['low_delta'] = np.subtract(stats[new]['low'],stats[base]['low']).tolist()
        checks = dict(clean=avg[0,0]>=rules['min_clean_delta_pp']/100-1e-12,
                      fpr=max(stats[new]['fpr'])<=rules['max_each_fpr_pct']/100+1e-12,
                      fpr_increase=max(avg[:,3])<=rules['max_each_fpr_delta_pp']/100+1e-12,
                      low=report['low_delta'][0]<=rules['max_low_clean_delta_pp']/100+1e-12)
        report['constraints'] = {k:bool(v) for k,v in checks.items()}
        report['passed'] = report['credible']['passed'] and all(checks.values())
        if label=='G':
            report['protection'] = evidence(report,source[1]-source[0],diff[:,1,0]-diff[:,0,0],'shift')
        contrasts[label] = report
    def interaction(a):
        return (a['S13']-a['S13K'])-(a['C13']-a['C13K'])
    x = interaction(obs)
    inter = summary(x.mean(0),interaction(bs))
    inter['credible'] = evidence(inter,interaction(src)[1],x[:,1,0],'crf32')
    inter['clean_source'] = interaction(src)[0].tolist()
    inter['clean_seed'] = x[:,0,0].tolist()
    contrasts['interaction'] = inter
    decisions.update({k:contrasts[k]['passed'] for k in ('G','L_S','L_C')})
    decisions['preferential_learning'] = decisions['L_S'] and inter['credible']['passed']
    decisions['protection'] = decisions['G'] and contrasts['G']['protection']['passed']
    for cell in ('S13','C13'):
        ref = [contrasts[cell+' vs '+r] for r in REFERENCES]
        decisions['replace_'+cell] = (all(q['passed'] and q['crf32']['fixed'][0]>=anchors['min_crf32_delta_pp']/100
                                           for q in ref) and exchange[cell]['both_detected']['net'][0]>0)
    decisions['next'] = ('matched-seven' if decisions['G'] or
        max(stats[k]['equal'][1] for k in ('S13','C13'))>stats['D_P6']['equal'][1] else 'probe-readout')
    return contrasts,decisions


def main(dst):
    check(dst.parent==ROOT,'write only inside run')
    free(ROOT,32<<20)
    queue,training = verify_queue()
    inputs = read(DATA/'receipt.json')
    panel = Panel(RUNS)
    table,points,calls = collect(panel,queue)
    obs,bs,hits,src,stats = aggregate(panel,table,points,calls)
    exchange = exchanges(panel,hits)
    effects,decisions = compare(obs,bs,src,stats,exchange)
    dst.mkdir(exist_ok=False)
    sizes = np.array([E['source_counts'][s] for s in SOURCES])
    columns = ['recall','equal','auc','fpr','low','pika','no_sora','wild','wild_paired','recall1','fpr1']
    with (dst/'scores.csv').open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['model','view','threshold5','threshold1',*columns,*SOURCES])
        for name,res in points.items():
            for v in VIEWS:
                q = res[v]
                writer.writerow([name,v,res['cut'],res['cut1'],*[q[field] for field in columns],*(q['hits']/sizes)])
    write(dst/'result.json',dict(sources=SOURCES,counts=sizes.tolist(),eval=E,stats=stats,effects=effects,
                                  decisions=decisions,exchange_order=['fake','real'],exchange=exchange))
    write(dst/'training.json',dict(inputs=inputs, queue=queue, pilots=read(ROOT/'capacity.json'),
          synthetic=read(ROOT/'synthetic.json'),preflight=read(ROOT/'preflight.json'),training=training))
    write(dst/'receipt.json',dict(**provenance(),training_commit=queue['commit'],complete=sha(ROOT/'complete.json'),
          files={k:sha(dst/k) for k in ('result.json','scores.csv','training.json')},verified=True))
    print('complete',decisions,sha(dst/'receipt.json'))


if __name__=='__main__':
    main(Path(sys.argv[1]))
