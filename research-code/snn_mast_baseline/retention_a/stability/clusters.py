"""All calculations condition on the same frozen endpoints. Last axis = ancestor."""
from itertools import product
import numpy as np

from evidence import ARMS, CFG, DIRS, N, OTHER, PAIRS, S, SEEDS, SHARED, VIEWS, kind, require


def flags(one,two,physical_fake):
    """For a physical fake, one=unseen model, two=seen model for that exact clip."""
    m = len(one)
    x,y = one.sum(0),two.sum(0)
    h,w = x>m/2,y>m/2
    flip = ((0<x)&(x<m)) | ((0<y)&(y<m))
    stable = h & w
    directional = h & ~w if physical_fake else h ^ w
    residual = flip & ~(stable|directional)
    other = ~(stable|directional|residual)
    require(np.all(np.stack((stable,directional,residual,other)).sum(0)==1), 'partition')
    return dict(stable_hard=stable, directional=directional,seed_flip_residual=residual,other=other,
                any_seed_flip=flip,first_only_majority=h&~w,second_only_majority=w&~h,
                common_all=(x==m)&(y==m),common_zero=(x==0)&(y==0),tie=(x*2==m)|(y*2==m))


def transitions(x,y):
    return dict(original=x,crf32=y,persistent=x&y,added=~x&y,corrected=x&~y)


def cross_signals(raw,crf,seen_raw,seen_crf):
    added = ~raw & crf
    simultaneous = added & ~seen_raw & seen_crf
    return dict(cross_only_original=raw & ~seen_raw,cross_only_crf32=crf & ~seen_crf,
                seen_only_original=~raw & seen_raw,seen_only_crf32=~crf & seen_crf,
                new_cross_only=added & ~simultaneous,new_cross_strict=added & ~seen_raw & ~seen_crf,
                new_cross_final_seen_hit=added & ~seen_crf,new_both=simultaneous,
                new_seen_only=(~seen_raw & seen_crf) & ~added)


def concentration(count):
    total = int(count.sum())
    hhi = float(count@count)/total**2 if total else None
    out = dict(events=total,affected=int((count>0).sum()),repeat=int((count>=2).sum()),
               max_events=int(count.max()),hhi=hhi,effective_ancestors=1/hhi if total else None,
               repeated_event_pct=100*int(count[count>=2].sum())/total if total else None)
    for k in CFG['top']:
        out[f'top{k}_pct'] = 100*int(np.sort(count)[-k:].sum())/total if total else None
    return out


def seed_reference(mask):
    # Independent row permutations of each seed preserve its error rate exactly.
    p = mask.mean(1)
    pmf = np.ones(1)
    for prob in p:
        pmf = np.convolve(pmf,[1-prob,prob])
    m,n = mask.shape
    k = mask.sum(0)
    den = m*(m-1)*n
    return dict(common=int((k==m).sum()),expected_common=n*pmf[-1],
                majority=int((k>m/2).sum()),expected_majority=n*pmf[m//2+1:].sum(),
                expected_repeat=n*pmf[2:].sum(),pair_agree_error_pct=100*float(k@(k-1))/den,
                expected_pair_agree_error_pct=100*(p.sum()**2-p@p)/(m*(m-1)),
                pair_disagree_pct=200*float(k@(m-k))/den)


class Resample:
    def __init__(self,n=N,draws=None):
        b = CFG['bootstrap']
        rng = np.random.Generator(np.random.PCG64(b['seed']))
        self.w = rng.multinomial(n, np.full(n,1/n), size=draws or b['draws']).astype(np.float64)
        self.n = n
        self.rows, self.values = [],[]

    def add(self, arm, scope, target, event, metric, vector):
        require(vector.shape==(self.n,) and np.isfinite(vector).all(),'one value per ancestor')
        self.rows.append(dict(arm=arm,scope=scope,target=target,event=event,metric=metric,
                              n=self.n,count=int(vector.sum()),pct=100*vector.mean()))
        self.values.append(vector)

    def summarize(self):
        require(self.rows, 'empty resampling input')
        for start in range(0,len(self.rows),128):
            v = np.stack(self.values[start:start+128], axis=1).astype(float)
            q = np.quantile((self.w@v)*(100/self.n),CFG['bootstrap']['quantiles'],axis=0)
            for i,(l,h) in enumerate(q.T):
                self.rows[start+i].update(lo_pct=float(l),hi_pct=float(h))
        return self.rows


def per_cell(err,boot):
    seeds,hist,clusters = [],[],[]
    def describe(arm,d,target,event,mask):
        k = mask.sum(0)
        key = dict(arm=arm,train=d,target=target,role=kind(d,target),event=event)
        counts = np.bincount(k,minlength=S+1)
        require(sum(counts)==N and counts@np.arange(S+1)==mask.sum(),'histogram')
        hist.append(dict(**key,**{f'k{i}':int(x) for i,x in enumerate(counts)}))
        clusters.append(dict(**key,**concentration(k),**seed_reference(mask)))
        for label,idx in [('any',k>0),('repeat',k>=2),('majority',k>S/2),('all',k==S),
                          ('mixed',(k>0)&(k<S)),('tie',k*2==S)]:
            boot.add(arm,d,target,event,label,idx)
    for j,k,t in product(range(2), range(2), range(3)):
        d,a,r = DIRS[j],ARMS[k],('real','H','W')[t]
        x,y = err[:,j,k,:,t].transpose(1,0,2)
        by_event = transitions(x,y)
        if r==OTHER[d]:
            seen_raw,seen_crf = err[:,1-j,k,:,t].transpose(1,0,2)
            by_event.update(cross_signals(x,y,seen_raw,seen_crf))
        for event,mask in by_event.items():
            describe(a,d,r,event,mask)
        boot.add(a,d,r,'codec','both_signs',by_event['added'].any(0)&by_event['corrected'].any(0))
        for i,s in enumerate(SEEDS):
            row = dict(seed=s,train=d,arm=a,target=r,role=kind(d,r),n=N)
            row.update({name:int(mask[i].sum()) for name,mask in by_event.items()})
            require(row['added']-row['corrected']==row['crf32']-row['original'],'net')
            seeds.append(row)
    return dict(per_seed=seeds,histograms=hist,concentration=clusters)


def groups(err,boot):
    joint,combined = [],[]
    for target in ('real','H','W','held_pair'):
        # For a single target, take its own transfer model first. Real/paired: H train first.
        if target in DIRS:
            r = DIRS.index(target)
            first,second = err[:,1-r,:,:,r+1],err[:,r,:,:,r+1]
        elif target=='real':
            first,second = err[:,0,:,:,0],err[:,1,:,:,0]
        else:
            first,second = err[:,0,:,:,2],err[:,1,:,:,1]
        sides = [transitions(q[:,:,0],q[:,:,1]) for q in (first,second)]
        for event in sides[0]:
            labels = []
            for k,arm in enumerate(ARMS):
                x,y = [side[event][:,k] for side in sides]
                marks = flags(x,y,target in DIRS)
                labels.append(marks)
                for name,mask in marks.items():
                    boot.add(arm,'class',target,event,name,mask)
                # Joint count grid retains all source overlaps, including zeros.
                mat = np.bincount(x.sum(0)*(S+1)+y.sum(0),minlength=(S+1)**2).reshape(S+1,S+1)
                require(mat.sum()==N, 'joint histogram')
                for i,row in enumerate(mat):
                    joint.append(dict(arm=arm,target=target,event=event,k_first=i,
                                      **{f'second_{j}':int(z) for j,z in enumerate(row)}))
                if target in ('real','held_pair'):
                    counts = x.sum(0)+y.sum(0)
                    combined.append(dict(arm=arm,target=target,event=event,**concentration(counts)))
                    boot.add(arm,'direction_overlap',target,event,'both_affected',x.any(0)&y.any(0))
            for m in labels[0]:
                boot.add('both','arm_intersection',target,event,m,labels[0][m]&labels[1][m])
            for j in range(2):
                x = sides[j][event]
                if target in ('real','held_pair'):
                    for pred,z in [('any',x.any(0)),('majority',x.sum(0)>S/2),('all',x.all(0))]:
                        boot.add('both',DIRS[j],target,event,'both_arms_'+pred,z[0]&z[1])
        for k,arm in enumerate(ARMS):
            plus = [side['crf32'][:,k].sum(0)>side['original'][:,k].sum(0) for side in sides]
            for name,mask in [('first_only',plus[0]&~plus[1]),('second_only',plus[1]&~plus[0]),
                              ('both',plus[0]&plus[1]),('neither',~plus[0]&~plus[1])]:
                boot.add(arm,'codec_net_worse',target,'paired',name,mask)
    for k,arm in enumerate(ARMS):
        for v,view in enumerate(VIEWS):
            cross = []
            for j in (0,1):
                held = err[:,j,k,v,2-j].sum(0)>S/2
                seen = err[:,1-j,k,v,2-j].sum(0)>S/2
                cross.append(held & ~seen)
                fp = err[:,j,k,v,0].sum(0)>S/2
                boot.add(arm,DIRS[j],'real_and_held',view,'both_majority',fp&held)
            for label,mask in [('H_to_W_only',cross[0]&~cross[1]),('W_to_H_only',cross[1]&~cross[0]),
                               ('both',cross[0]&cross[1]),('neither',~cross[0]&~cross[1])]:
                boot.add(arm,'transfer_majority','held_pair',view,label,mask)
    return dict(joint_votes=joint,combined_concentration=combined)


def reference_strata(raw,treated):
    k = treated.sum(0)
    m = len(treated)
    plus = (~raw&treated).sum(0)
    return {'other_seeds_crf32':dict(zero=k==0,minority=(k>0)&(k<=m/2),
               majority=(k>m/2)&(k<m),unanimous=k==m),
            'other_seeds_added':dict(zero=plus==0,once=plus==1,repeat=plus>=2)}


def relate_upc(err,upc,boot):
    out = []
    for j,k,t in product(range(2),range(2),range(3)):
        d,arm,target = DIRS[j],ARMS[k],('real','H','W')[t]
        if target==d:
            continue
        # No shared seed contributes to the reference classification.
        raw,crf = err[len(SHARED):,j,k,:,t].transpose(1,0,2)
        categories = reference_strata(raw,crf)
        for u,v in PAIRS:
            x,y = [upc[:,j,k,'UPC'.index(w),t] for w in (u,v)]
            added,corrected = ~x&y,x&~y
            for strat,levels in categories.items():
                require((np.stack(list(levels.values())).sum(0)==1).all(),'strata')
                for name,mask in levels.items():
                    f,g = added[:,mask],corrected[:,mask]
                    net = g.astype(int).sum(0)-f.astype(int).sum(0)
                    gains = boot.w[:,mask]@net * (50/(N*len(SHARED)))
                    lo,hi = np.quantile(gains,CFG['bootstrap']['quantiles'])
                    out.append(dict(arm=arm,train=d,target=target,role=kind(d,target),before=u,after=v,
                        stratification=strat,group=name,ancestors=int(mask.sum()),decisions=int(mask.sum())*len(SHARED),
                        errors_before=int(x[:,mask].sum()),added=int(f.sum()),corrected=int(g.sum()),
                        affected=int((f|g).any(0).sum()),both_signs=int((f.any(0)&g.any(0)).sum()),
                        net_saved=int(net.sum()),denominator=2*N*len(SHARED),
                        contribution_pp=float(net.sum())*50/(N*len(SHARED)),lo_pp=float(lo),hi_pp=float(hi)))
    return out


def analyze(err,upc,boot):
    result = per_cell(err,boot)
    result.update(groups(err,boot))
    result['upc_strata'] = relate_upc(err,upc,boot)
    result['proportions'] = boot.summarize()
    return result
