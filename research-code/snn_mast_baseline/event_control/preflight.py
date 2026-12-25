"""Synthetic engineering checks. No media, cache or detector checkpoint is opened."""
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'event_a'))
from common import CFG, GPU_LOCK, ROOT, check, free, lock_new
from worker import query

if __name__ == '__main__' and sys.argv[1:] == ['gpu']:
    os.environ['CUDA_VISIBLE_DEVICES'] = query('gpu','uuid')[0]

from reference import Dense, Detector, mask_scores, masks, torch
from engine import configure, gradient_check, optimizer_for, peak, sync, update
from event_model import build


def clips(n, side):
    a = torch.rand(n, 8, 7, side, side)
    a[:, 0] = 0
    a[:, 1, 4] = 0
    return a


def cpu():
    network = dict(width=32, depth=2, heads=4, channel_width=3)
    dense = Dense(17, network)
    original = Detector(False, False, dense_reference=True, **network)
    original.load_state_dict(dense.state_dict())
    x = clips(2, 4)
    y = torch.tensor([1., 0.])
    out = dense(x)
    expected = original(x, torch.randn(2, 512), torch.randn(2, 16))['auxiliary']
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    for z in (out, expected):
        torch.nn.functional.binary_cross_entropy_with_logits(z, y).backward()
    gradient_check(dense)
    for p, q in zip(dense.parameters(), original.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
    keep = masks('cpu')
    check((keep['edge'] | keep['center']).all() and (keep['edge'] & keep['center']).sum()==92, 'mask overlap')
    for model in [dense, build(17,'TD',dict(CFG,network=network))]:
        with torch.no_grad():
            score, diag = model.eval()(clips(2,14), True)
            a = mask_scores(model, diag['gate'])
            torch.testing.assert_close(a[:,0], score, atol=0, rtol=0)
            check(torch.isfinite(a).all() and (a[:,1]!=a[:,2]).any(), 'insensitive synthetic response')
    print(json.dumps({'cpu':'matched dense scores, gradients, empty masks and two disjoint masks'}))


def gpu():
    free(ROOT)
    with lock_new(GPU_LOCK):
        uuid = query('gpu','uuid')[0]
        check(uuid not in query('compute-apps','gpu_uuid'), 'GPU is occupied')
        check(os.environ['CUDA_VISIBLE_DEVICES'] == uuid, 'GPU changed')
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        for arm in ('OD','AN'):
            net = (Dense(17) if arm=='AN' else build(17,arm)).to(device).train()
            opt,_ = optimizer_for(net)
            sample = SimpleNamespace(x=clips(8,14),y=torch.tensor([0.,1.]*4))
            torch.cuda.reset_peak_memory_stats(device)
            for i in range(3):
                start = time.perf_counter()
                loss, norm = update(net,opt,sample,torch.arange(8),device)
                sync(device)
                print(json.dumps(dict(arm=arm,synthetic=True,n=8,iteration=i+1,
                      seconds=time.perf_counter()-start,loss=float(loss),grad_norm=float(norm),
                      grad_keys=list(gradient_check(net)),**peak(device)), allow_nan=False),flush=True)
            del net,opt,_,sample
            torch.cuda.empty_cache()


if __name__ == '__main__':
    configure()
    cpu()
    if sys.argv[1:] == ['gpu']:
        gpu()
