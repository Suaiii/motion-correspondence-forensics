"""Local instrumentation around the frozen Detector. Keep only microbatch tensors."""
import torch
from model import Detector
from ar6_core import A, CONDITIONS, PAIRS, check

P = tuple(A['time_index'])
INV = tuple(P.index(i) for i in range(8))
STEPS = ('x','history','v','activation','u','fusion', *(f'block{i}' for i in range(1,9)),
         'gate_map','gate_mean','gate_max','gate_sd','head_mean','head_max','head_sd','ema')
END = ('projection','logit')
# Changes after fusion are driven by the activation. Post-reset u feeds the next step only.
CHAIN = ('x','history','v','activation','fusion', *(f'block{i}' for i in range(1,9)),
         'gate_map','gate_stats','head_stats','projection','logit')


def reorder(x, order):
    return x.index_select(1, torch.tensor(order, device=x.device))


def dynamics(model, x, mode, field=None):
    """Transparent input recurrence. History is the actual (unscaled) read of u."""
    check(model.integrate and x.shape[1:3] == (8,7), 'integrated B4 projection')
    perm = mode in ('T1','T1_restore','reset_restore')
    restore = mode in ('T1_restore','reset_restore')
    reset = mode in ('T2','reset_restore')
    spatial = mode in ('aligned','sham','identity')
    check((field is not None) == spatial, 'field condition')
    if spatial:
        check(field.shape == (len(x),6,196) and field.dtype == torch.long, 'field geometry')
    if perm:
        x = reorder(x, P)
    theta = model.log_threshold.exp().clamp(.05, 10)[None, :, None, None, None]
    tau = (2 * model.log_tau.exp()).clamp(1,20)[None, :, None, None, None]
    decay = 1 - tau.reciprocal()
    zero = torch.zeros_like(x[:, 0])
    h, v, a, u = [], [], [], []
    for t, step in enumerate(x.unbind(1)):
        if reset or not t:
            read = zero
        elif t >= 2 and mode == 'T3':
            read = u[t-2]
        elif t >= 2 and spatial:
            prev = u[-1].flatten(-2)
            index = field[:,t-2,None,None,:].expand_as(prev)
            read = prev.gather(-1, index).reshape_as(step)
        else:
            read = u[-1]
        h.append(read)
        v.append(step + decay * read)
        a.append(model.activate(v[-1] / theta))
        u.append(v[-1] - a[-1] * theta)
    values = dict(x=x, history=torch.stack(h,1), v=torch.stack(v,1), activation=torch.stack(a,1), u=torch.stack(u,1))
    return {k: reorder(z, INV) for k,z in values.items()} if restore else values


class TraceDetector(Detector):
    """The inherited T0 forward is available without hooks via mode=None."""
    mode = None

    def input_dynamics(self, projected):
        if self.mode is None:
            return super().input_dynamics(projected)
        trace = dynamics(self, projected, self.mode, self.field)
        self.record.update(trace)
        return trace['activation']

    def read_gate_statistics(self, statistics):
        if self.mode is None:
            return super().read_gate_statistics(statistics)
        if self.mode == 'T1_head':
            statistics = reorder(statistics, P)
        self.record['head_stats'] = statistics
        for name, values in zip(('head_mean','head_max','head_sd'), statistics.unbind(-1), strict=True):
            self.record[name] = values
        temporal = super().read_gate_statistics(statistics)
        self.record['projection'] = temporal
        return temporal

    def capture(self, predict, arm, batch, mode, field=None, t0=None):
        check(self.mode is None and not self.training and not torch.is_grad_enabled(), 'frozen inference')
        check(mode in (*CONDITIONS,'identity','reset_restore'), mode)
        self.mode, self.field, self.record = mode, field, {}
        def fusion(module, args, out):
            self.record['fusion'] = out.unflatten(0, (len(batch), 8))
        def block(idx):
            def observe(module, args, out):
                self.record[f'block{idx}'], self.record[f'mlp{idx}'] = out
            return observe
        def gate(module, args, out):
            self.record['gate_map'] = out.squeeze(-1).sigmoid()
        def ema(module, args):
            self.record['ema'] = args[0]
        hooks = [self.anomaly_projection.register_forward_pre_hook(ema)]
        try:
            if mode == 'T1_head':
                # Share T0's entire frozen trunk, including the gate before the readout.
                self.record.update(t0)
                temporal = self.read_gate_statistics(t0['gate_stats'])
                score = self.auxiliary_head(temporal).flatten()
            else:
                hooks.append(self.fusion.register_forward_hook(fusion))
                hooks.append(self.gate.register_forward_hook(gate))
                hooks.extend(m.register_forward_hook(block(i)) for i,m in enumerate(self.blocks,1))
                score, _ = predict(arm, self, batch)
                stats = self.record['head_stats']
                self.record['gate_stats'] = stats
                for key, x in zip(('gate_mean','gate_max','gate_sd'), stats.unbind(-1), strict=True):
                    self.record[key] = x
            self.record['logit'] = score
            return self.record
        finally:
            for hook in hooks:
                hook.remove()
            self.record = self.field = self.mode = None


def step_mean(t):
    return t.reshape(len(t), 8, -1).mean(-1) if t.ndim > 2 else t


def delta(a, b):
    # Absolute difference BEFORE any pooling. Never infer equality from equal means.
    mad = torch.stack([step_mean((a[k] - b[k]).abs()) for k in STEPS], 1)
    finish = torch.stack([(a[k] - b[k]).abs().reshape(len(mad),-1).mean(1) for k in END], 1)
    return mad, finish


def compact(model, predict, arm, batch, aligned, sham, reference):
    means, blocks, logits, differences, final = [], [], [], {}, {}
    t0 = saved = None
    for name in CONDITIONS:
        field = {'aligned':aligned, 'sham':sham}.get(name)
        trace = model.capture(predict, arm, batch, name, field=field, t0=t0)
        if name == 'T0':
            t0 = trace
            check(torch.equal(trace['logit'], reference), 'T0 instrumented path vs unmodified predict')
        elif name == 'aligned':
            saved = trace
        if name != 'T0':
            key = ('aligned','T0') if name == 'aligned' else ('T0', name)
            if key in PAIRS:
                differences[key], final[key] = delta(trace,t0)
        if name == 'sham':
            key = ('aligned','sham')
            differences[key], final[key] = delta(saved,trace)
            for tag, left, right in [('aligned',saved,t0), ('sham',trace,t0)]:
                # Test all zero-movement examples, including their full pathway.
                zero = (aligned == torch.arange(196, device=batch.device)).flatten(1).all(1)
                if tag == 'aligned':
                    diff, tail = differences['aligned','T0'], final['aligned','T0']
                else:
                    diff, tail = delta(left,right)
                check(not ((diff.flatten(1).ne(0).any(1) | tail.ne(0).any(1)) & zero).any(), 'zero move '+tag)
        means.append(torch.stack([step_mean(trace[k]) for k in STEPS], 1))
        blocks.append(torch.stack([trace[f'mlp{i}'] for i in range(1,9)], 1))
        logits.append(trace['logit'])
    result = dict(step=torch.stack(means,1), mlp=torch.stack(blocks,1), logits=torch.stack(logits,1),
                  mad=torch.stack([differences[p] for p in PAIRS],1), end=torch.stack([final[p] for p in PAIRS],1))
    return {k:v.cpu().numpy() for k,v in result.items()}
