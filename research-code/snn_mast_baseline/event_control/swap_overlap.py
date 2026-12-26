"""Post-hoc count of same-ID errors in the already completed 2x2 replay. No new scores."""
import numpy as np
from swap import OUT, SPEC, free, check, pin, read, sha, version
from material import load_material, name
from paired import HELD, REAL, SEEDS, subsets


# Column order follows the two single swaps and the actual transcode, conditional on a correct 00.
def changes(values, truth):
    good = values==truth
    lost = good[:,0,None]&~good[:,1:]
    joint = lost[:,2]
    return dict(n=len(good),initial=int(good[:,0].sum()),lost=int(joint.sum()),
                pixel_lost=int(lost[:,0].sum()),trajectory_lost=int(lost[:,1].sum()),
                lost_and_pixel=int((joint&lost[:,0]).sum()),lost_and_trajectory=int((joint&lost[:,1]).sum()),
                lost_and_both=int((joint&lost[:,0]&lost[:,1]).sum()),
                only_joint=int((joint&~lost[:,0]&~lost[:,1]).sum()))


def shared(x,y,truth):
    same = (x[:,0]==truth)&(y[:,0]==truth)
    a,b = x[same,1:]==truth,y[same,1:]==truth
    return dict(n=len(x),common=int(same.sum()),left=(a&~b).sum(0).tolist(),right=(b&~a).sum(0).tolist(),
                both=(a&b).sum(0).tolist(),neither=(~a&~b).sum(0).tolist())


def main():
    import torch
    torch.set_num_threads(1)
    code = version()
    free(OUT)
    audit = read(OUT/'verification.json')
    check(audit['verified'] and audit['config']==code['config'] and audit['plan']==code['plan'] and
          all(sha(OUT/(k+'.json'))==h for k,h in audit['files'].items()),'primary seals')
    cells = read(OUT/'cells.json')
    rec = read(OUT/'receipt.json')
    rows,_ = load_material()
    pools = subsets(rows)
    ids = sorted(set(pools['scale320']) & set(pools['crf32']))
    labels = np.array([name(rows[i]) for i in ids])
    report = {}
    for seed in SEEDS:
        preds = {}
        for a in SPEC['arms']:
            tag = f'{seed}-{a}'
            path = OUT/'predictions'/(tag+'.npz')
            check(sha(path)==rec['endpoints'][tag]['sha256'],'frozen scores changed')
            with np.load(path,allow_pickle=False) as z:
                check(z['sample_id'].tolist()==ids and z['ancestor_id'].tolist()==[rows[i]['ancestor_id'] for i in ids],
                      'identity')
                preds[a] = np.column_stack([z[k] for k in SPEC['order']])>cells[tag]['threshold']
        for g in (*HELD,REAL):
            pos = g!=REAL
            values = {k:v[labels==g] for k,v in preds.items()}
            group = {k:changes(v,pos) for k,v in values.items()}
            for k,entry in group.items():
                base = cells[f'{seed}-{k}']['groups'][g]
                check([entry[x] for x in ('pixel_lost','trajectory_lost','lost')]==base['added_error'][1:] and
                      entry['lost']==entry['lost_and_pixel']+entry['lost_and_trajectory']-
                      entry['lost_and_both']+entry['only_joint'],'partition')
            for b in ('OD','SF'):
                group['SD-'+b] = shared(values['SD'],values[b],pos)
            report[f'{seed}/{g}'] = group
    out = OUT/'overlap.json'
    pin(out,dict(**code,verified=True,posthoc=True,primary=sha(OUT/'verification.json'),
                 order=SPEC['order'][1:],cells=report))
    print('matched original decisions and paired misses',sha(out))


if __name__=='__main__':
    main()
