"""Fit the two preregistered CPU references once, checking fitted weights independently."""
from pathlib import Path
import sys
import numpy as np
import torch
from material import CONFIG, DATA, DEV, ROOT, CLEAN, check, free, load_material, name, pin, sha, snapshot
from common import atomic, lock_new, read
from rates import cutoffs, evaluate

HERE = Path(__file__).resolve().parent
if (HERE.parent/'event_c/contract.py').is_file():
    source = HERE.parent/'event_c'
else:
    source = ROOT/'eval/c_contract/research-code/snn_mast_baseline/event_c'
config = source.parents[2]/'research/records/2026-12-25-snn-event-coding/c/config.json'
check(sha(source/'contract.py') == '05230d97082419fd66ca5c6ceb25aba8f154b3bfcef7a4f0e69ffcd97e51edad'
      and sha(config) == '568f82ab8cc3f5058fe3ff19943481b5c795b8012f61a6a5700b8c60841bd7bd', 'C contract revision')
sys.path.insert(0,str(source))
from contract import fit, score


def verify_fit(x, y, model):
    a = torch.from_numpy(x)
    m, s, w = map(torch.from_numpy,model)
    torch.testing.assert_close(m, a.mean(0))
    torch.testing.assert_close(s, a.std(0,unbiased=False).clamp_min(1e-6))
    w.requires_grad_(True)
    logits = ((a-m)/s)@w[:-1] + w[-1]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(y))
    (loss + .0005 * w[:-1].square().sum()).backward()
    residual = float(w.grad.abs().max())
    check(residual<=1e-8, 'reference optimum check')
    return residual


def features(pack):
    result = []
    for r in pack['residual'].split(256):
        x = r.flatten(3).double()
        result.append(torch.cat([x.mean(-1),x.std(-1,unbiased=False)],2).flatten(1).numpy())
    return dict(semantic=pack['video'].numpy().astype(np.float64),statistics=np.vstack(result))


def run(folder):
    free(folder)
    version = snapshot()
    rows, data = load_material()
    d = folder/'refs'
    d.mkdir(exist_ok=True)
    target = d/'refs.npz'
    check(not target.exists() and not target.with_suffix('.json').exists(), 'references exist')
    split = np.asarray([x['split'] for x in rows.values()])
    source_codes = np.array([name(x) for x in rows.values()])
    train = split == 'train'
    y = np.array([x['label'] for x in rows.values()],np.float64)[train]
    check(len(y)==12000 and y.sum()==6000 and sum(split=='calibration')==1000, 'reference split')
    output = dict(sample_id=np.array(list(rows)))
    models, quality, diagnostic = {}, {}, {}
    for label, x in features(data).items():
        model, detail = fit(x[train],y)
        quality[label] = dict(**detail, independent_gradient=verify_fit(x[train],y,model))
        models[label] = dict(zip(('mean','scale','weights_bias'),(m.tolist() for m in model)))
        v = output[label+'_logit'] = score(x,model)
        result = evaluate(v[split==DEV],source_codes[split==DEV],cutoffs(v[split=='calibration']))
        diagnostic[label] = result
        print(label, quality[label], {k:result[k] for k in ('recall','eq','auc','fpr','seen','worst')})
    atomic(target,lambda f:np.savez(f,**output))
    with np.load(target,allow_pickle=False) as z:
        check(all(np.array_equal(z[k],v) for k,v in output.items()), 'reference readback')
    meta = dict(commit=version['commit'], verified=True, clean_sha256=CLEAN,
                manifest_sha256=CONFIG['source_sha256'], n=len(rows), contract_sha256=sha(source/'contract.py'),
                config_sha256=sha(config), sha256=sha(target), fit=quality, numpy=np.__version__)
    pin(target.with_suffix('.json'),dict(**meta,model=models))
    pin(ROOT/'control/references.json',dict(**meta,results=diagnostic))


if __name__ == '__main__':
    torch.set_num_threads(2)
    folder = ROOT/'eval'
    with lock_new(folder/'refit.lock'):
        run(folder)
