"""Read-only CPU check of the Dec 25 SD/SF neurons. Feed train_a.json on stdin."""
import hashlib
import json
from pathlib import Path
import sys

import torch


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(4 << 20), b''):
            h.update(part)
        return h.hexdigest()


def measure(net, x):
    # Same microbatch order and eval mode in both passes.
    logits, levels = [], []
    for b in x.split(8):
        z, obs = net(b, diagnostics=True)
        logits.append(z.clone())
        levels.append(obs['levels'][:, 1:].clone())
    return torch.cat(logits), torch.cat(levels)


@torch.inference_mode()
def audit(root, record):
    torch.set_num_threads(4)
    code = root / 'code_a' / record['commit']
    check(record['verified'] and sha(code/'code.tar') == record['archive_sha256'], 'archive')
    sys.path.insert(0, str(code/'src/research-code/snn_mast_baseline/event_a'))
    from common import snapshot
    from event_model import build
    from engine import model_hash
    check(all(record[k] == v for k, v in snapshot().items()), 'version')
    clean = root/'data/clean.pt'
    check(sha(clean) == record['clean_sha256'], 'training cache')
    pack = torch.load(clean, weights_only=True, mmap=True, map_location='cpu')
    rows = pack['rows']
    ix = [i for i, r in enumerate(rows) if r['split'] == 'train']
    check(len(ix) == len({rows[i]['sample_id'] for i in ix}) == 12000, 'train IDs')
    ix.sort(key=lambda i: hashlib.sha256(('lif-audit-v1|' + rows[i]['sample_id']).encode()).digest())
    chosen = sum(([i for i in ix if rows[i]['label'] == y][:16] for y in (0, 1)), [])
    check(len(chosen) == 32 and all(rows[i]['real_source']=='kinetics400' if j<16 else
                                  rows[i]['generator']=='pika' for j,i in enumerate(chosen)), 'training sample')
    ids = [rows[i]['sample_id'] for i in chosen]
    x = pack['residual'][chosen]
    out = []
    for e in record['endpoints']:
        seed, arm = e['seed'], e['arm']
        if arm not in ('SD','SF'):
            continue
        folder = root/'train'/f'seed{seed}'/arm
        h = json.loads((folder/'latest.json').read_bytes())
        pt = folder/h['file']
        check(sha(pt) == h['sha256'] == e['checkpoint_sha256'], 'checkpoint')
        state = torch.load(pt, weights_only=True, map_location='cpu')
        check(state['identity'] == h['identity'] and h['identity']['arm'] == arm and
              h['identity']['seed'] == seed and state['progress']['steps'] == 1880 and
              state['progress']['visits'] == 120000, 'identity')
        net = build(seed,arm).eval()
        check(not net.log_tau.any() and not net.log_threshold.any(), 'initializer')
        net.load_state_dict(state['model'])
        check(model_hash(net) == e['state_sha256'], 'model')
        tau = (2 * net.log_tau.exp()).tolist()
        vth = net.log_threshold.exp().tolist()
        z, a = measure(net, x)
        net.log_tau.zero_()
        net.log_threshold.zero_()
        ref, b = measure(net, x)
        check(all(t.isfinite().all() for t in (a,b,z,ref)), 'finite')
        delta = (z-ref).double().abs()
        out.append(dict(arm=arm, seed=seed, sha256=h['sha256'], tau=tau, vth=vth,
                        first_grad_l2={k:state['progress']['first_gradients'][k] for k in ('log_tau','log_threshold')},
                        input_mae=(a-b).abs().double().mean().item(),
                        input_unequal=(a!=b).double().mean().item(),
                        logit_sd=z.double().std(correction=0).item(), logit_mae=delta.mean().item(),
                        logit_max_change=delta.max().item()))
    check({(t['arm'],t['seed']) for t in out} == {(a,s) for a in ('SD','SF') for s in (17,29,43)}
          and len(out) == 6, 'arms')
    return dict(commit=record['commit'], clean_sha256=record['clean_sha256'],
                sample_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                train_per_class=16, torch=str(torch.__version__), steps=1880,
                order=['HF','Sobel','Chroma','AbsDiff','Diff2','displacement','curvature'],
                initial={'tau':2,'vth':1}, endpoints=out)


if __name__ == '__main__':
    result = audit(Path(sys.argv[1]), json.load(sys.stdin)['summary'])
    print(json.dumps(result, indent=2, allow_nan=False))
