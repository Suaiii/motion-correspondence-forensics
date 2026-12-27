"""Post hoc test of real-vs-claimed gain in local disagreement, with no refit."""
from collections import defaultdict, Counter

import numpy as np
import torch

from p1_run import (OUT, DOC, DATA, check, sha, read, pin, main, align, CFG, compete, audit)
from p1_write import pools
from rates import REAL, HELD

PARENT = "385ffc8e61df94fa7dcac88aff5c2a17c855733a36f889d98c4c1f7d2b1591a2"


def signed(x):
    # 640 times (pixel group minus X) in units of q/16, then center over the four sites.
    d = 8*x[:, :, :5].sum(2)-20*x[:, :, 5:].sum(2)
    return d-d.mean(-1, keepdim=True)


def accumulate(table, before, after, primary):
    q, y = [pools(u[:,2:]) for u in (before,after)]
    moves = (y-q).clamp_min(0)
    count = moves.sum((2,5))
    a,b = signed(q),signed(y)
    i = a.abs().argmax(-1,keepdim=True)
    check(torch.equal(moves.sum(2).gather(-1,i).squeeze(-1),count),'destinations')
    check(torch.equal((a==b).all(-1), (count==0)|(count==7)), 'cancellation')
    def measures(d):
        x = d.abs()
        return dict(selected=x.gather(-1,i).squeeze(-1), maximum=x.amax(-1),
                    span=x.amax(-1)-x.amin(-1), mean=x.mean(-1))
    findings = measures(a),measures(b)
    for pop,selected in [('full',torch.ones_like(count,dtype=torch.bool)),
                         ('main',torch.as_tensor(primary)[:,None,None,None])]:
        for key,mask in [('inactive',count==0),('partial',(count>0)&(count<7)),('all7',count==7)]:
            row = table[pop][key]
            ix = mask & selected
            row['pools'] += int(ix.sum())
            row['moved'] += int((count*ix).sum())
            for name in findings[0]:
                l,r = (item[name] for item in findings)
                row[name+'_old'] += float((l*ix).sum())
                row[name+'_new'] += float((r*ix).sum())
                row[name+'_up'] += int(((r>l)&ix).sum())
                row[name+'_down'] += int(((r<l)&ix).sum())
                row[name+'_same'] += int(((r==l)&ix).sum())


def summarize(stats):
    output = {}
    for pop,table in stats.items():
        table['active'] = table['partial']+table['all7']
        table['overall'] = table['inactive']+table['active']
        n = table['overall']['pools']
        moved = table['overall']['moved']
        result = output[pop] = {}
        for key,row in table.items():
            cnt = row['pools']
            item = result[key] = dict(pools=cnt, fraction=cnt/n,
                                       moved=row['moved'], moved_share=row['moved']/moved)
            for name in ('selected','maximum','span','mean'):
                data = item[name] = {k:row[name+'_'+k] for k in ('up','down','same')}
                check(sum(data.values())==cnt,'denominator')
                data.update(before=row[name+'_old']/cnt/640, after=row[name+'_new']/cnt/640)
            if key in ('inactive','all7'):
                check(item['mean']['same']==cnt,'mean equality')
    return output


def run():
    torch.set_num_threads(3)
    version = main.version()
    receipt = read(OUT/'receipt.json')
    check(sha(OUT/'receipt.json')==PARENT and sha(OUT/'usage.json')==receipt['files']['usage']
          and sha(DOC/'run.json')==receipt['config'],'parent')
    report = {}
    for v in CFG['views']:
        check(sha(DATA/(v+'.pt'))==receipt['seals'][v],'cache')
        pack = torch.load(DATA/(v+'.pt'),weights_only=True,map_location='cpu',mmap=True)
        ids = [i for i,r in enumerate(pack['rows']) if r['split']=='development_test']
        check(len(ids)==receipt['counts'][v],'development selection')
        stats = {k:defaultdict(Counter) for k in ('full','main')}
        for j in range(0,len(ids),80):
            batch = ids[j:j+80]
            primary = np.array([(pack['rows'][i]['generator'] or pack['rows'][i]['real_source'])
                                in (REAL, *HELD) for i in batch])
            x = pack['residual'][batch].double()
            q = 16*align.fac.write(x/(1+x),*CFG['encoders']['D'])
            y = compete(q,CFG['routes']['R'],True)
            audit(q,y,True)
            accumulate(stats,q,y,primary)
        report[v] = summarize(stats)
        full = report[v]['full']['overall']
        check(full['pools']==len(ids)*6*49 and report[v]['main']['overall']['pools']==8876*6*49,
              'population')
        check(full['moved']==read(OUT/'usage.json')['DR'][v]['moved'],'old transfer mismatch')
        print(v,report[v]['main']['active'],flush=True)
    pin(OUT/'common.json',dict(commit=version['commit'], archive=version['archive'],
        parent=PARENT, plan=sha(DOC/'COMMON.md'), verified=True, views=report))
    print(sha(OUT/'common.json'))


if __name__=='__main__':
    run()
