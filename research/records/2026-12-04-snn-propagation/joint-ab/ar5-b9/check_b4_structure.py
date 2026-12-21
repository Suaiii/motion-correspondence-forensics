"""CPU-only structural checks, no data or trained model. Run with project torch venv."""
from pathlib import Path
from subprocess import check_output
import torch

ROOT = Path(__file__).resolve().parents[5]
REV = '14aa9f1b61793855a6fa90680f510553b63e3d89'
def code(name):
    path = f'{REV}:research-code/snn_mast_baseline/{name}.py'
    namespace = {'__name__': name}
    exec(compile(check_output(['git', '-C', ROOT, 'show', path]), path, 'exec'), namespace)
    return namespace

Detector = code('model')['Detector']
features = code('features')
torch.set_num_threads(1)
torch.manual_seed(101)
torch.set_grad_enabled(False)

# Exercise actual residual functions on 3 synthetic clips. No CLIP weights.
frames = torch.rand(3, 8, 3, 224, 224)
xy, _ = features['trajectory_features'](torch.randn(3, 8, 196, 16), torch.randn(3, 8, 16))
x = torch.cat([features['pixel_residual'](frames), xy], dim=2)
assert x[:, 0].count_nonzero().item() == 0
print('rev', REV, 'torch', torch.__version__)
for discrete in (True, False):
    torch.manual_seed(101)
    m = Detector(True, discrete, block_scale=2.).eval()
    z, info = m.temporal_features(x, diagnostics=True)
    gate = info['gate']
    g0 = float((gate[:, 0] - gate[:1, 0]).abs().max())
    assert g0 < 1e-6
    # A patch repeats or moves right 1 grid unit per step. Intervene
    # at the input to the first block, after integration + fusion.
    h = torch.randn(1, 1, 1, 256).expand(2, 8, 196, 256).clone()
    target = torch.randn(256)
    for t in range(1, 8):
        h[0, t, 85] = target
        h[1, t, 85 + t-1] = target
    for block in m.blocks:
        h, _ = block(h, m.activate_block)
    g = m.gate(h).squeeze(-1).sigmoid()
    stats = torch.stack((g.mean(-1), g.amax(-1), g.std(-1, unbiased=False)), dim=-1)
    logit = m.auxiliary_head(m.read_gate_statistics(stats))
    diff = float((logit[0]-logit[1]).abs().max())
    delta = float((g[0]-g[1]).abs().max())
    assert delta > 1e-5 and diff < 1e-5
    # Test the existing input dynamics in isolation with a known moving
    # subthreshold drive. Undo displacement before calling the same function.
    p = torch.zeros(1, 8, 7, 1, 14, 14)
    for t in range(1, 8):
        p[:, t, 0, 0, 6, t] = .4
    aligned = torch.stack([p[:, t].roll(1-t, dims=-1) for t in range(8)], dim=1)
    rates = [m.input_dynamics(v)[0,:,0].sum((1,2,3)).tolist() for v in (p, aligned)]
    if discrete:
        assert sum(rates[0]) == 0 and sum(rates[1]) > 0
    print('discrete',discrete,'first_gate_delta',g0,'moved_gate_delta',delta,'score_delta',diff)
    print('drive=.4, per-step emitted mass, unaligned vs ideal alignment:',rates)

# Reproduce AR4 motion diagnostic from the normalized pixel maps.
speed = (1, 4, 16)
video = torch.zeros(len(speed),8,3,224,224)
for b, v in enumerate(speed):
    for t in range(8):
        left = 8 + t*v
        video[b,t,:,64:128,left:left+64] = 1.
raw = video.diff(dim=1).abs().mean((1,2,3,4))
proxy = features['pixel_residual'](video)[:,1:,:5].abs().mean((1,2,3,4))
for s, a, b in zip(speed,raw,proxy):
    print(f'speed={s:2} px/frame  pre-normalization RGB MAE={a:.7f}  AR4 motion proxy={b:.7f}')
assert raw[-1] > raw[0]*15.99 and max(abs(proxy-34/35)) < .001

# A cyclic shift is an exact correspondence ONLY for the specified synthetic
# translation. Compare history transport with the canonical-coordinate result.
torch.manual_seed(101)
m = Detector(True, True, block_scale=2.).eval()
def transport(drive, offset):
    u = torch.zeros_like(drive[:, 0])
    tau = (2*m.log_tau.exp()).clamp(1,20)[None,:,None,None,None]
    theta = m.log_threshold.exp().clamp(.05,10)[None,:,None,None,None]
    out = []
    for i, step in enumerate(drive.unbind(1)):
        history = u.roll(offset, dims=-1) if i>=2 else u
        u = step + (1-1/tau)*history
        s = m.activate(u/theta)
        u = u-s*theta
        out.append(s)
    return torch.stack(out,1)
assert torch.equal(transport(p,0),m.input_dynamics(p))
guided = transport(p,1)
canonical = m.input_dynamics(aligned)
assert torch.equal(guided,torch.stack([canonical[:,t].roll(t-1,dims=-1) for t in range(8)],1))
for name,drive in [('moving',p),('stationary',aligned)]:
    print(name, 'nonzero outputs for shifts 0, +1, -1:',
          [int(transport(drive,d).count_nonzero()) for d in (0,1,-1)])
