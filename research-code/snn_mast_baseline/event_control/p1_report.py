"""Validate P1 summary files and derive readable rates offline. No model inputs needed."""
import csv
import hashlib
import json
from pathlib import Path


DOC = Path(__file__).resolve().parents[3]/'research/records/2026-12-26-snn-event-next/p1'


def get(p, digest=None):
    raw = p.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('content changed '+str(p))
    return json.loads(raw)


def near(a,b):
    if abs(a-b)>1e-10:
        raise ValueError(f'anchor mismatch: {a} vs {b}')


def report():
    receipt = get(DOC/'receipt.json')
    cfg = get(DOC/'run.json', receipt['config'])
    if hashlib.sha256((DOC/'PLAN.md').read_bytes()).hexdigest() != receipt['plan']:
        raise ValueError('plan changed')
    docs = {k:get(DOC/(k+'.json'), receipt['files'][k])
            for k in ('summary','usage','estimates5','estimates1')}
    old = DOC.parents[1]/'2026-12-26-snn-event-match/balance1'
    seals = get(old/'receipt.json',cfg['anchor'])
    prior = get(old/'summary.json',seals['files']['summary'])
    prior_mix = get(old/'fused.json',seals['files']['fused'])
    prior_usage = get(old.parent/'predict1/usage.json')['E']
    metrics = ['recall','fpr','eq','low','auc','recall1','fpr1']
    values = []
    for key,views in docs['summary'].items():
        name = key.removeprefix('mix_')
        for v in cfg['views']:
            row = views[v]
            if name=='semantic' or name.endswith('I'):
                baseline = prior if name==key and name!='semantic' else prior_mix
                control = baseline['semantic' if name=='semantic' else name[0]+'_trace_rare'][v]
                for m in metrics:
                    near(row[m],control[m])
                for src,cell in row['source'].items():
                    for m in ('n','hits','hits1'):
                        near(cell[m],control['source'][src][m])
            for suffix in ('5','1'):
                ci = docs['estimates'+suffix][key][v]
                for m in ('recall','fpr'):
                    near(row[m+('' if suffix=='5' else '1')],ci[m]['point'])
            values.append(dict(arm=key,view=v,**{m+'_pct':round(row[m]*100,5) for m in metrics}))
    for enc in ('D','Z'):
        for v in cfg['views']:
            base = docs['usage'][enc+'I'][v]
            if enc=='D':
                for m in ('units','nonzero'):
                    near(base[m],prior_usage[v]['full']['all'][m]['total'])
                    near(base['delta_'+m],prior_usage[v]['cost']['all'][m]['total'])
            for route in cfg['routes']:
                observed = docs['usage'][enc+route][v]
                for m in ('units','nonzero','units_by_time'):
                    if observed[m]!=base[m]:
                        raise ValueError('budget mismatch: '+m)
                if sum(observed['moved_by_time'][:2])!=0:
                    raise ValueError('prefix changed')
    if len(values) != 38 or not receipt['verified']:
        raise ValueError('incomplete results')
    post = get(DOC/'common.json')
    if post['parent'] != hashlib.sha256((DOC/'receipt.json').read_bytes()).hexdigest() or \
            post['plan'] != hashlib.sha256((DOC/'COMMON.md').read_bytes()).hexdigest():
        raise ValueError('post hoc reference')
    for v,panels in post['views'].items():
        near(panels['full']['overall']['moved'],docs['usage']['DR'][v]['moved'])
        near(panels['main']['overall']['pools'],8876*6*49)
        for panel in panels.values():
            near(panel['active']['pools']+panel['inactive']['pools'],panel['overall']['pools'])
            near(panel['all7']['pools']*7,panel['all7']['moved'])
            near(panel['active']['selected']['same'],panel['all7']['pools'])
            for name in ('selected','maximum','span','mean'):
                for field in ('up','down','same'):
                    near(panel['partial'][name][field]+panel['all7'][name][field],
                         panel['active'][name][field])
                for k,r in panel.items():
                    near(sum(r[name][m] for m in ('up','down','same')),r['pools'])
                    if k in ('inactive','all7'):
                        near(r[name]['same'], r['pools'])
    with (DOC/'rates.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(values[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(values)
    print('verified prior endpoints and all fixed levels:',len(values))


if __name__ == '__main__':
    report()
