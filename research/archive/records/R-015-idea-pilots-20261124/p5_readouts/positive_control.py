"""Implementation diagnostic only; synthetic signals are not research evidence."""
import json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from run import KINDS, Readout, auc

torch.set_num_threads(2)
results = []
for scenario in ['class_mean_shift', 'class_period4_amplitude']:
    generator = torch.Generator().manual_seed(981)
    x = torch.randn(48, 49, 32, generator=generator) * .05
    labels = torch.tensor([0.,1.] * 24)
    if scenario == 'class_mean_shift':
        x += (2 * labels - 1)[:, None, None] * .8
    else:
        phase = torch.arange(49) * (2 * math.pi / 4)
        signal = phase.cos() - phase.cos().mean()
        x += labels[:, None, None] * signal[None, :, None] * 2
    train, test = torch.arange(36), torch.arange(36,48)
    mu, sd = x[train].mean((0,1),keepdim=True), x[train].std((0,1),keepdim=True).clamp_min(1e-6)
    x = (x-mu)/sd
    for kind in KINDS:
        torch.manual_seed(0)
        model = Readout(kind)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        started = time.monotonic()
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[train]),labels[train])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            scores = model(x[test],diagnostics=True).numpy()
        results.append(dict(scenario=scenario,kind=kind,test_auc=auc(scores[::2],scores[1::2]),training_loss=float(loss.detach()),spike_rate=getattr(model,'last_spike_rate',None),seconds=time.monotonic()-started))
out = dict(purpose='Synthetic implementation positive controls, not evidence of video performance',same_60_epoch_budget=True,results=results)
Path(__file__).with_name('POSITIVE_CONTROL.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
