"""Local, standard-library recount from returned tables. No data or server access."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

DOC = Path(__file__).resolve().parents[3]/'research/records/2026-12-24-snn-retention/a'


def require(flag,detail):
    if not flag:
        raise ValueError(detail)


def records(folder,name):
    with (folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def close(x,y):
    require(abs(float(x)-float(y))<1e-9,(x,y))


def totals(folder):
    endpoints = records(folder,'endpoints')
    swaps = records(folder,'exchanges')
    intervals = records(folder,'intervals')
    counts = {}
    for row in endpoints:
        n,mode,d,arm,c,s = [row[k] for k in ('panel','mode','train','arm','condition','seed')]
        require(int(n)==int(row['n_per_role']),'denominator')
        if mode=='equal5':
            close(row['fpr_pct'],5)
            continue
        fp,seen,held = [int(row[k]) for k in ('fp','seen_hit','held_hit')]
        for k,t in [('fpr_pct',fp),('seen_pct',seen),('held_pct',held)]:
            close(row[k],100*t/int(n))
        close(row['E_pct'],50*(fp+int(n)-held)/int(n))
        counts[n,mode,d,arm,c,s] = (fp,seen,held)
    require(len(counts)==len(swaps)==144 and len(intervals)==1800,'table dimensions')
    result = defaultdict(list)
    for r in swaps:
        n,mode,d,arm,a,b,s = [r[k] for k in ('panel','mode','train','arm','before','after','seed')]
        size = int(n)
        require(int(r['real_n'])==int(r['seen_n'])==int(r['held_n'])==size and int(r['denominator'])==2*size,'full denominators')
        values = [int(r[g])-int(r[l]) for g,l in [('fp_added','fp_corrected'),('seen_found','seen_lost'),('held_found','held_lost')]]
        before,after = [counts[n,mode,d,arm,c,s] for c in (a,b)]
        require(values==[y-x for x,y in zip(before,after)],'transitions')
        net = values[2]-values[0]
        require(net==int(r['net']),'net exchange')
        close(r['gain_pp'],50*net/size)
        for scope in (d,'macro'):
            for sub in (arm,'i1d1-i1d0'):
                sign = -1 if sub!=arm and arm=='i1d0' else 1
                for metric,t in zip(('fpr_delta_pp','seen_delta_pp','held_delta_pp','gain_pp'),(*values,net/2)):
                    # An interaction is the difference of arm means, not their half-difference.
                    result[n,mode,scope,sub,a+'to'+b,metric,s].append(sign*t*100/size*(1 if arm==sub else 2))
    idx = {}
    for row in intervals:
        key = tuple(row[k] for k in ('panel','mode','train','arm','measure','metric'))
        if key[1] not in ('fixed5','fixed1') or not key[-1].endswith('_pp'):
            continue
        seeds = ['101','103','107']
        x = [mean(result[(*key,s)]) for s in seeds]
        for i,s in enumerate(seeds):
            close(x[i],row['seed'+s])
            close(mean(x[:i]+x[i+1:]),row['omit'+s])
        close(mean(x),row['point'])
        idx[key] = row
    require(len(idx)==432,'fixed-point contrasts')
    def get(scope,pair,metric='gain_pp',arm='i1d1'):
        return idx['989','fixed5',scope,arm,pair,metric]
    flags = {}
    for pair in ('CtoP','UtoP'):
        both = get('macro',pair)
        flags[pair+'_directions'] = all(float(get(d,pair)['point'])>1e-12 for d in ('H','W'))
        flags[pair+'_macro'] = float(both['point'])>=.5
        flags[pair+'_lower'] = float(both['lo'])>1e-12
        flags[pair+'_omit'] = all(float(both['omit'+s])>=-1e-12 for s in ('101','103','107'))
    flags['fpr'] = all(float(get(d,'UtoP','fpr_delta_pp')['point'])<=.5 for d in ('H','W'))
    limits = {}
    for arm in ('i1d1','i1d0'):
        limits[arm] = False
        for r in records(folder,'balance'):
            if r['arm']!=arm or r['role']=='seen':
                continue
            ratio = float(r['P_to_C_l1'] or 0)
            flag = int(r['activity_flags'])>=11 or not .8<=ratio<=1.25
            require(flag==bool(int(r['limit_attribution'])),'interpretation')
            limits[arm] |= flag
    gate = dict(criteria=flags,screen_pass=all(flags.values()),attribution_limited=limits,
                positive_interaction_lower=float(get('macro','CtoP',arm='i1d1-i1d0')['lo'])>1e-12)
    return idx,gate


def main():
    folder = DOC/'results'
    receipt = json.loads((folder/'receipt.json').read_text())
    outcome = json.loads((folder/'exit.json').read_text())
    require(outcome['exit_code']==receipt['exit_code']==0 and outcome['receipt_sha256']==sha256((folder/'receipt.json').read_bytes()).hexdigest(),'receipt')
    require(receipt['inputs']['snapshot']['config_sha256']==sha256((DOC/'config.json').read_bytes()).hexdigest(),'config')
    for name,item in receipt['stats']['tables'].items():
        path = folder/(name+'.csv')
        require(sha256(path.read_bytes()).hexdigest()==item['sha256'] and len(records(folder,name))==item['rows'],name)
    idx,gate = totals(folder)
    require(gate==receipt['stats']['gate']==receipt['verification']['gate'],'gate')
    print('commit',receipt['commit'],'fixed contrasts',len(idx),'screen',gate['screen_pass'])
    for arm in ('i1d1','i1d0','i1d1-i1d0'):
        for pair in ('CtoP','UtoP'):
            rows = [idx['989','fixed5',d,arm,pair,'gain_pp'] for d in ('H','W','macro')]
            print(arm,pair,'H→W, W→H, macro pp',*[round(float(r['point']),5) for r in rows],
                  '95% from paired cloud draws',*[round(float(rows[-1][k]),5) for k in ('lo','hi')])
    print(json.dumps(gate,indent=2))


if __name__=='__main__':
    main()
