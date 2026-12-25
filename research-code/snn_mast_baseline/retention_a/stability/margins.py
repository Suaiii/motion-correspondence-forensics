"""Integer checks and partial identification when the archived scores are offline.

These are deterministic limits from counts, never estimates of unseen overlaps.
"""
from functools import lru_cache
from itertools import product
import math

from evidence import ALL, ARMS, CELLS, CFG, DIRS, N, OTHER, PAIRS, S, SEEDS, SHARED, VIEWS, kind, require


def tail_bounds(n, total, low, high, threshold):
    """Necessary bounds on the number of sources with at least threshold errors.

    If m rows can have >= t votes, every other row can have at most t-1.
    For exact column counts the lower bound is attainable by packing the first
    m rows and spreading each column's remaining votes cyclically. Complement
    all cells to bound the opposite tail. Unknown column counts give outer bounds.
    """
    s = len(low)
    require(s == len(high) and all(0<=l<=u<=n for l,u in zip(low,high)) and
            sum(low)<=total<=sum(high) and 1<=threshold<=s, 'inconsistent margins')
    def minimum(size, lo, hi, t):
        if t==1:
            return next(m for m in range(max(lo), n+1) if sum(min(x,m) for x in hi) >= size)
        # For t>1, either capacity constraint can bind. Checking the small integer
        # grid also handles flat regions and avoids monotonicity assumptions.
        for m in range(n+1):
            cap = (n-m)*(t-1)
            if size > m*s+cap:
                continue
            if sum(max(0,x-m) for x in lo) <= cap and size <= sum(min(x,m) for x in hi)+cap:
                return m
        raise ValueError('infeasible capacity')
    lower = minimum(total,low,high,threshold)
    upper = n-minimum(s*n-total,[n-x for x in high],[n-x for x in low],s+1-threshold)
    require(lower<=upper,'empty bound')
    return lower,upper


@lru_cache(None)
def marginal_bootstrap(n, k):
    """Exact marginal source bootstrap for a binary tag observed on k of n rows."""
    if k==0 or k==n:
        return k,k
    p = k/n
    cdf, out = 0., []
    for i in range(n+1):
        logpmf = (math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)+
                  i*math.log(p)+(n-i)*math.log1p(-p))
        cdf += math.exp(logpmf)
        for q in CFG['bootstrap']['quantiles'][len(out):]:
            if cdf >= q:
                out.append(i)
        if len(out)==2:
            break
    return tuple(out)


def show_bounds(row, name, interval):
    lo,hi = interval
    require(0<=lo<=hi<=N, (name,interval))
    row.update({name+'_min':lo,name+'_max':hi})


def add_class(rows, key, label, interval):
    lo,hi = interval
    require(0<=lo<=hi<=N, (label,interval))
    rows.append(dict(**key,category=label,n=N,count_min=lo,count_max=hi,
                     pct_min=100*lo/N,pct_max=100*hi/N,
                     outer_lower_pct=100*marginal_bootstrap(N,lo)[0]/N,
                     outer_upper_pct=100*marginal_bootstrap(N,hi)[1]/N))


def overlap(x,y,n=N):
    return max(0,x[0]+y[0]-n),min(x[1],y[1])


def exclude(x,y):
    return max(0,x[0]-y[1]),min(x[1],N-y[0])


def inverse(x):
    return N-x[1],N-x[0]


def xor(x,y):
    return max(0,x[0]-y[1],y[0]-x[1]),min(N,x[1]+y[1],2*N-x[0]-y[0])


def description(first,second,physical_fake):
    """For a fake the first side is held. A majority there identifies stable OR directional."""
    left, right = first['majority'], second['majority']
    stable = overlap(left,right)
    directional = exclude(left,right) if physical_fake else xor(left,right)
    remaining = inverse(left) if physical_fake else overlap(inverse(left),inverse(right))
    # Remaining videos with no flip have all-zero first and uniform second votes.
    # Uniform second may include all-one for a fake where only the seen side misses.
    uniform = inverse(second['mixed']) if physical_fake else inverse(second['any'])
    rest = overlap(inverse(first['any']),uniform)
    mixed = (max(0,remaining[0]-rest[1]),min(remaining[1]-rest[0],first['mixed'][1]+second['mixed'][1]))
    return dict(stable_hard=stable,directional=directional,seed_flip_residual=mixed,other=rest,
                any_seed_flip=(max(first['mixed'][0],second['mixed'][0]),min(N,first['mixed'][1]+second['mixed'][1])))


def event_columns(x,y,mode):
    if mode=='original':
        return x,x
    if y is None:
        return {'crf32':(0,N),'persistent':(0,x),'added':(0,N-x),'corrected':(0,x)}[mode]
    return {'crf32':(y,y),'persistent':(max(0,x+y-N),min(x,y)),
            'added':(max(y-x,0),min(N-x,y)), 'corrected':(max(x-y,0),min(x,N-y))}[mode]


def event_bounds(total,columns):
    low,high = zip(*columns)
    ret = {m:tail_bounds(N,total,low,high,t) for m,t in
           [('any',1),('repeat',2),('majority',S//2+1),('all',S)]}
    ret['mixed'] = (max(0,ret['any'][0]-ret['all'][1]),min(N,ret['any'][1]-ret['all'][0]))
    return ret


def top_bounds(total,columns,k):
    lo,hi = zip(*columns)
    q,r = divmod(total,N)
    # Balanced counts minimize the top k. At most k votes per column can land there.
    return k*q+min(r,k),min(sum(min(k,x) for x in hi),total-sum(max(0,x-k) for x in lo))


def joint_changes(up,uc,cp):
    """For binary predictions, whenever P and C both differ from U, they agree."""
    twice = sum(up)+sum(uc)-sum(cp)
    require(twice>=0 and twice%2==0, 'triangle parity')
    both = twice//2
    require(both<=min(sum(up),sum(uc)), 'disagreement triangle')
    # Both flips can either correct or introduce U errors. Tight bounds given
    # the three pairs, with independent choices possible in each seed.
    low = max(0,both-min(up[0],uc[0]))
    high = min(up[1],uc[1],both)
    require(low<=high and cp[0]==up[0]+uc[1]-both and cp[1]==up[1]+uc[0]-both,
            'inconsistent signed pair counts')
    return both,low,high


def overlap_table(ev):
    out = []
    for a,d in product(ARMS,DIRS):
        for r in ('real',OTHER[d]):
            up, uc, sums = [0,0],[0,0],[0,0,0]
            eligible = 0
            for s in SHARED:
                def pair(x,y):
                    return ev.exchange[s,d,a,r,x,y]
                eligible += ev.replay[s,d,a,r,'U']
                x,y = pair('U','P'),pair('U','C')
                z = joint_changes(x,y,pair('C','P'))
                up = [i+j for i,j in zip(up,x)]
                uc = [i+j for i,j in zip(uc,y)]
                sums = [i+j for i,j in zip(sums,z)]
            both,lo,hi = sums
            out.append(dict(arm=a,train=d,target=r,role=kind(d,r),decisions=N*len(SHARED),
                            u_errors=eligible,p_fix=up[1],p_add=up[0],c_fix=uc[1],c_add=uc[0],
                            p_only_changed=sum(up)-both,c_only_changed=sum(uc)-both,
                            both_changed=both,neither_changed=N*len(SHARED)-sum(up)-sum(uc)+both,
                            both_fix_min=lo,both_fix_max=hi,p_only_fix_min=up[1]-hi,p_only_fix_max=up[1]-lo))
    return out


def tables(ev):
    per_seed, totals, events, classes, cross, upc, bounds = [],[],[],[],[],[],{}
    for s,d,a in CELLS:
        for r in ('real','H','W'):
            x,y = [ev.errors.get((s,d,a,r,v)) for v in VIEWS]
            per_seed.append(dict(seed=s,train=d,arm=a,target=r,role=kind(d,r),n=N,cut5=ev.cuts[s,d,a],
                                 original_errors=x,crf32_errors=y,delta_errors=None if y is None else y-x))
    for (d,a,r),(bad,good,old,correct) in ev.swaps.items():
        key = dict(train=d,arm=a,target=r,role=kind(d,r))
        totals.append(dict(**key,n=N,decisions=ALL,original=old+good,crf32=old+bad,
                           added=bad,corrected=good,persistent=old,neither=correct,
                           net_added=bad-good,persistent_pct_of_crf32=100*old/(old+bad)))
        for mode,number in [('original',old+good),('crf32',old+bad),('persistent',old),('added',bad),('corrected',good)]:
            cols = [event_columns(ev.errors[s,d,a,r,'original'],ev.errors.get((s,d,a,r,'crf32')),mode) for s in SEEDS]
            out = dict(**key,event=mode,n=N,total=number)
            estimates = event_bounds(number,cols)
            for k,ci in estimates.items():
                show_bounds(out,k,ci)
            for k in CFG['top']:
                l,h = top_bounds(number,cols,k)
                out[f'top{k}_pct_min'],out[f'top{k}_pct_max'] = (100*l/number,100*h/number) if number else (None,None)
            events.append(out)
            bounds[d,a,r,mode] = estimates
    for a,v in product(ARMS,(*VIEWS,'persistent','added','corrected')):
        for r in ('real','H','W','held_pair'):
            if r in DIRS:
                one,two = bounds[OTHER[r],a,r,v],bounds[r,a,r,v]
            else:
                one,two = [bounds[d,a,OTHER[d] if r=='held_pair' else r,v] for d in DIRS]
            for k,ci in description(one,two,r in DIRS).items():
                add_class(classes,dict(arm=a,target=r,event=v),k,ci)
        if v not in VIEWS:
            continue
        for d in DIRS:
            r = OTHER[d]
            same = [ev.errors[s,r,a,r,v] for s in SEEDS]
            held = [ev.errors[s,d,a,r,v] for s in SEEDS]
            lo = sum(max(0,x-y) for x,y in zip(held,same))
            hi = sum(min(x,N-y) for x,y in zip(held,same))
            new,other = ev.swaps[d,a,r][0],ev.swaps[r,a,r][0]
            paired = dict(arm=a,train=d,target=r,view=v,decisions=ALL,miss_held=sum(held),miss_seen=sum(same),
                          cross_only_min=lo,cross_only_max=hi,net_held_minus_seen=sum(held)-sum(same),
                          added_only_min=None,added_only_max=None,strict_added_only_min=None,strict_added_only_max=None)
            if v=='crf32':
                still_right = ev.swaps[r,a,r][3]
                paired.update(added_only_min=max(0,new-other),added_only_max=min(new,ALL-other),
                              strict_added_only_min=max(0,new+still_right-ALL),strict_added_only_max=min(new,still_right))
            cross.append(paired)
    for a,d,(u,v) in product(ARMS,DIRS,PAIRS):
        def count(role,j):
            return sum(ev.exchange[s,d,a,role,u,v][j] for s in SHARED)
        bad,good,miss,found = count('real',0),count('real',1),count(OTHER[d],0),count(OTHER[d],1)
        net = good-bad+found-miss
        upc.append(dict(arm=a,train=d,before=u,after=v,decisions=2*N*len(SHARED),fp_added=bad,fp_corrected=good,
                        held_lost=miss,held_found=found,net_saved=net,gain_pp=50*net/(N*len(SHARED)),
                        activity_flags=sum(ev.flags[s,d,a] for s in SHARED),pairs=21,
                        dose_ratio_real=ev.balance[d,a,'real']['P_to_C_l1'],dose_ratio_held=ev.balance[d,a,'held']['P_to_C_l1']))
    return dict(seed_margins=per_seed,transitions=totals,event_bounds=events,class_bounds=classes,
                transfer_bounds=cross,upc_totals=upc,upc_overlap=overlap_table(ev))
