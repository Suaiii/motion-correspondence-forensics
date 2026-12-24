"""Frozen prefix counterfactuals. A perturbed target is never a parent of another."""
import torch
from model import Detector
from ar7_core import A, CFG, CONDITIONS, LAYERS, check


def order(mode, t):
    check(mode in CONDITIONS and 0 <= t < 8, 'condition or step')
    ids = list(range(t))
    if mode != 'T0' and t in A['swaps'][mode]['targets']:
        i,j = (t + offset for offset in A['swaps'][mode]['offsets'])
        ids[i],ids[j] = ids[j],ids[i]
    return ids


def replay(model, x, mode, base=None):
    """Share only the *unaltered* part of each prefix. h is the raw post-reset state read."""
    check(x.ndim==6 and x.shape[1:3]==(8,7) and mode in CONDITIONS,'projected events')
    check((base is None)==(mode=='T0'), 'original branch required')
    theta = model.log_threshold.exp().clamp(.05,10)[None,:,None,None,None]
    tau = (2 * model.log_tau.exp()).clamp(1,20)[None,:,None,None,None]
    leak = 1 - tau.reciprocal() if model.integrate else 0.
    def step(state, index):
        v = x[:,index] + leak * state
        a = model.activate(v / theta)
        return v,a,v-a*theta
    if mode=='T0':
        state = torch.zeros_like(x[:,0])
        outputs = []
        for t in range(8):
            v,a,u = step(state,t)
            outputs.append((state,v,a,u))
            state = u
        return {k:torch.stack(seq,1) for k,seq in zip(('history','v','activation','u'),zip(*outputs),strict=True)}
    result = {k:base[k].clone() for k in ('history','v','activation','u')}
    for t in A['swaps'][mode]['targets']:
        prefix = order(mode,t)
        start = t + A['swaps'][mode]['offsets'][0]
        state = base['history'][:,start]
        for index in prefix[start:]:
            state = step(state,index)[2]
        v,a,u = step(state,t)
        for k,value in zip(result,(state,v,a,u),strict=True):
            result[k][:,t] = value
    return result


def naive(model, x, mode):
    """Independent reference. Rebuild all eight prefixes from zero without sharing."""
    theta = model.log_threshold.exp().clamp(.05,10).reshape(1,-1,1,1,1)
    tau = (2*model.log_tau.exp()).clamp(1,20).reshape(1,-1,1,1,1)
    h,v,a,u = [],[],[],[]
    for t in range(8):
        seq = list(range(t+1))
        if (mode=='N' and t>=3) or (mode=='Nlate' and t>=5):
            seq[-3:-1] = reversed(seq[-3:-1])
        elif mode=='F' and t>=5:
            seq[-5:-3] = reversed(seq[-5:-3])
        state = torch.zeros_like(x[:,0])
        for j in seq:
            old = state
            voltage = x[:,j] + (1-tau.reciprocal()) * old if model.integrate else x[:,j]
            z = voltage / theta
            output = ((z+.5).floor() if model.discrete else z).clamp(0,4)/4
            state = voltage - output * theta
        h.append(old)
        v.append(voltage)
        a.append(output)
        u.append(state)
    return {k:torch.stack(seq,1) for k,seq in zip(('history','v','activation','u'),(h,v,a,u),strict=True)}


class PrefixDetector(Detector):
    mode = None

    def input_dynamics(self, projected):
        if self.mode is None:
            return super().input_dynamics(projected)
        self.trace['x'] = projected
        self.trace.update(replay(self,projected,self.mode,self.base))
        return self.trace['activation']

    def read_gate_statistics(self, statistics):
        z = super().read_gate_statistics(statistics)
        if self.mode is not None:
            self.trace.update(gate_stats=statistics, projection=z)
        return z

    def capture(self,predict,arm,batch,mode,base):
        check(self.mode is None and not self.training and not torch.is_grad_enabled(), 'frozen model only')
        self.mode,self.trace,self.base = mode,{},base
        def observe(name,transform):
            def hook(module,args,out):
                self.trace[name] = transform(out)
            return hook
        hooks = [self.fusion.register_forward_hook(observe('fusion',lambda y:y.unflatten(0,(len(batch),8)))),
                 self.gate.register_forward_hook(observe('gate_map',lambda y:y.squeeze(-1).sigmoid()))]
        hooks += [b.register_forward_hook(observe('block'+str(i),lambda y:y[0])) for i,b in enumerate(self.blocks,1)]
        try:
            self.trace['logit'] = predict(arm,self,batch)[0]
            return self.trace
        finally:
            for handle in hooks:
                handle.remove()
            self.mode = self.trace = self.base = None


def mean(x):
    return x.flatten(2).mean(-1)


def compact(model,predict,arm,batch,reference,cutoffs,pilot=False):
    """Only one original trace + one branch in memory. Persist summaries by clip and step."""
    base, near = None,None
    gates,logits,doses,deltas,tails,projections = [],[],[],[],[],[]
    unchanged = []
    for mode in CONDITIONS:
        z = model.capture(predict,arm,batch,mode,base)
        if mode=='T0':
            base = z
            check(torch.equal(z['logit'],reference), 'instrumented vs native T0')
        if pilot:
            oracle = naive(model,z['x'],mode)
            check(all(torch.equal(z[k],v) for k,v in oracle.items()), 'naive prefix '+mode)
            if mode=='T0':
                check(torch.equal(Detector.input_dynamics(model,z['x']),z['activation']), 'native dynamics')
        if mode!='T0':
            unchanged.append((z['x']==base['x']).all())
            left = A['swaps'][mode]['targets'][0]
            for k in ('activation','history','v','u','gate_stats'):
                unchanged.append((z[k][:,:left]==base[k][:,:left]).all())
        if mode=='N':
            near = z['gate_stats']
        if mode=='Nlate':
            joined = torch.cat((base['gate_stats'][:,:5],near[:,5:]),1)
            unchanged.append((joined==z['gate_stats']).all())
            if pilot:
                alt = model.auxiliary_head(model.read_gate_statistics(joined)).flatten()
                check(torch.equal(z['logit'],alt),'Nlate splice vs direct')
        gates.append(z['gate_stats'])
        logits.append(z['logit'])
        a = z['activation']
        diff = (a-base['activation']).flatten(2)
        eps = CFG['activation_abs_gt']
        inc,dec = [(v>eps).sum(-1,dtype=torch.int32) for v in (diff,-diff)]
        doses.append(torch.stack([mean(a.abs()),inc+dec,(a!=0).flatten(2).sum(-1,dtype=torch.int32),inc,dec],-1))
        if mode!='T0':
            deltas.append(torch.stack([mean((z[k]-base[k]).abs()) for k in LAYERS],-1))
            tails.append((z['projection']-base['projection']).abs().mean(-1))
        # Signed contributions from the two actual projection halves, including projection biases.
        projections.append((z['projection'].double()*model.auxiliary_head.weight.double()).reshape(len(batch),2,-1).sum(-1))
        del z
    check(torch.stack(unchanged).all().item(),'current input, untouched steps and splice')
    scores = torch.stack(logits,1)
    out = dict(gates=torch.stack(gates,1),dose=torch.stack(doses,1),mad=torch.stack(deltas,1),
               projection_mad=torch.stack(tails,1),logits=scores,paths=torch.stack(projections,1),
               decisions=scores[...,None]>scores.new_tensor(cutoffs))
    return {k:v.cpu().numpy() for k,v in out.items()}
