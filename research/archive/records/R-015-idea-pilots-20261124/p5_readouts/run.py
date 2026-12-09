"""Frozen P5 O/V exploratory readout comparison. CPU only; source grouped CV."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

KINDS = ['mean', 'comb', 'gru', 'leaky', 'hard_lif', 'resonate_fire']

def periodic_amplitude(x, period):
    t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
    angle = t * (2 * math.pi / period)
    centered = x - x.mean(1, keepdim=True)
    a = (centered * angle.cos()[None, :, None]).mean(1)
    b = (centered * angle.sin()[None, :, None]).mean(1)
    return (a.square() + b.square() + 1e-12).sqrt()

class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad / (1 + x.abs()).square()

class Readout(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.proj = nn.Linear(32, 16)
        if kind == 'gru':
            self.gru = nn.GRU(16, 16, batch_first=True)
        self.head = nn.Linear(48 if kind == 'comb' else 16, 1)

    def forward(self, x, diagnostics=False):
        x = self.proj(x).tanh()
        if self.kind == 'mean':
            h = x.mean(1)
        elif self.kind == 'comb':
            parts = [x.mean(1)]
            for period in (4, 8):
                parts.append(periodic_amplitude(x, period))
            h = torch.cat(parts, 1)
        elif self.kind == 'gru':
            h = self.gru(x)[0].mean(1)
        else:
            u = torch.zeros_like(x[:, 0])
            v = torch.zeros_like(u)
            states = []
            periods = x.new_tensor([4.] * 8 + [8.] * 8)
            c, s = (2 * math.pi / periods).cos(), (2 * math.pi / periods).sin()
            for xt in x.unbind(1):
                if self.kind == 'resonate_fire':
                    u, v = .95 * (c * u - s * v) + xt, .95 * (s * u + c * v)
                else:
                    u = .9 * u + xt
                if self.kind == 'leaky':
                    states.append(u)
                else:
                    z = Spike.apply(u - 1)
                    u = u - z
                    states.append(z)
            sequence = torch.stack(states, 1)
            h = sequence.mean(1)
            if diagnostics and self.kind in ('hard_lif', 'resonate_fire'):
                assert bool(((sequence == 0) | (sequence == 1)).all())
                self.last_spike_rate = float(h.detach().mean())
        return self.head(h).squeeze(-1)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def auc(real, fake, weights=None):
    real, fake = np.asarray(real), np.asarray(fake)
    w = np.ones(len(real)) if weights is None else weights
    return float((((fake[:, None] > real[None, :]) + .5 * (fake[:, None] == real[None, :])) * w[:, None] * w[None, :]).sum() / w.sum() ** 2)

def selfcheck():
    torch.manual_seed(11)
    x = torch.randn(6, 49, 32)
    for kind in KINDS:
        model = Readout(kind)
        logits = model(x, diagnostics=True)
        nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.,1.] * 3)).backward()
        grad = model.proj.weight.grad
        assert torch.isfinite(logits).all() and torch.isfinite(grad).all() and grad.abs().sum() > 0, kind
    assert auc([0, 0], [1, 1]) == 1
    assert auc([1, 1], [0, 0]) == 0
    assert auc([0, 0], [0, 0]) == .5
    for period in (4, 8):
        assert periodic_amplitude(torch.ones(2, 49, 16), period).max() < 1.1e-6
        wave = torch.cos(torch.arange(49) * 2 * math.pi / period)[None, :, None]
        assert periodic_amplitude(wave, period).item() > .45

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--fold', type=int, choices=range(5))
    args = ap.parse_args()
    torch.set_num_threads(2)
    selfcheck()
    if args.selfcheck:
        print('selfcheck passed: six finite-gradient heads; hard binary spikes; AUC orientation')
        return
    rows = [json.loads(s) for s in (args.input / 'pairs.jsonl').read_text().splitlines()]
    assert len(rows) == 24 and len({r['source_group'] for r in rows}) == 24
    rows.sort(key=lambda r: hashlib.sha256(('p5-fold-v1|' + r['source_group']).encode()).hexdigest())
    rng = np.random.default_rng(20261125)
    projection = np.linalg.qr(rng.normal(size=(1024, 32)))[0].astype(np.float32)
    features, labels, groups, receipt = [], [], [], []
    for i, row in enumerate(rows):
        for label, arm in enumerate(['O', 'V']):
            path = args.input / row['anchor_id'] / (arm + '_p5_baseDINOv3.npy')
            feature = np.load(path)
            assert feature.shape == (49, 1024) and np.isfinite(feature).all()
            features.append(feature @ projection)
            labels.append(label)
            groups.append(i)
            receipt.append(dict(anchor_id=row['anchor_id'], source_group=row['source_group'], arm=arm, path=str(path), sha256=sha(path), fold=i % 5))
    x = torch.tensor(np.stack(features))
    y = torch.tensor(labels, dtype=torch.float32)
    groups = np.asarray(groups)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(protocol_sha256=sha(Path(__file__).with_name('PROTOCOL.md')), code_sha256=sha(__file__), torch=torch.__version__, projection_sha256=hashlib.sha256(projection.tobytes()).hexdigest(), records=receipt)
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    metadata['input_fingerprint'] = fingerprint
    fold_list = [args.fold] if args.fold is not None else range(5)
    for fold in fold_list:
        train = torch.tensor(np.flatnonzero(groups % 5 != fold))
        test = torch.tensor(np.flatnonzero(groups % 5 == fold))
        mean = x[train].mean((0,1), keepdim=True)
        std = x[train].std((0,1), keepdim=True).clamp_min(1e-6)
        z = (x - mean) / std
        fold_out = args.output / f'fold{fold}'
        fold_out.mkdir(exist_ok=True)
        receipt_path = fold_out / 'INPUT_RECEIPT.json'
        if receipt_path.exists():
            assert json.loads(receipt_path.read_text()) == metadata, 'Refuse changed inputs/protocol on resume'
        else:
            receipt_path.write_text(json.dumps(metadata, indent=2))
        for seed in range(3):
            for kind in KINDS:
                dest = fold_out / f'{kind}_seed{seed}.json'
                if dest.exists():
                    old = json.loads(dest.read_text())
                    assert old['input_fingerprint'] == fingerprint
                    continue
                torch.manual_seed(seed)
                model = Readout(kind)
                opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
                started = time.monotonic()
                for epoch in range(60):
                    opt.zero_grad(set_to_none=True)
                    logits = model(z[train])
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, y[train])
                    assert torch.isfinite(loss), (fold, seed, kind, epoch)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    score = model(z[test], diagnostics=True).tolist()
                records = [dict(receipt[int(i)], label=int(y[i]), logit=v) for i, v in zip(test, score)]
                result = dict(fold=fold, seed=seed, kind=kind, parameters=sum(p.numel() for p in model.parameters()), epochs=60, seconds=time.monotonic()-started, training_loss=float(loss.detach()), test=records, code_sha256=metadata['code_sha256'], projection_sha256=metadata['projection_sha256'], input_fingerprint=fingerprint, spike_rate=getattr(model, 'last_spike_rate', None))
                temporary = dest.with_suffix('.tmp')
                temporary.write_text(json.dumps(result, indent=2))
                temporary.replace(dest)
                print(fold, seed, kind, result['seconds'], flush=True)

if __name__ == '__main__':
    main()
