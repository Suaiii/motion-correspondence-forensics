"""Post-hoc, no-fit fusion audit. Run at the cloud project root with the original PyTorch environment."""
from pathlib import Path
import hashlib, json, math
import numpy as np
import torch

root = Path('runs/r016_p08_followup_20261212_v2')
cache = Path('runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt')
assert hashlib.sha256(cache.read_bytes()).hexdigest() == 'bdf1c3bda7e688e9c1961c1d834775796514910747adbe576115645cb2504ce7'
rows = torch.load(cache, weights_only=True, map_location='cpu')['rows']
ix = np.array([i for i, r in enumerate(rows) if r['split']=='development_test'])
y = np.array([rows[i]['label'] for i in ix], bool)
roles = np.array([rows[i]['generator'] or 'real' for i in ix])
assert len(y)==3000 and y.sum()==2000
summary = json.loads((root/'final_summary.json').read_text())
results = {}
for seed in [17,29,43]:
    scores = {}
    for arm in ['semantic','i1d1','i1d0']:
        f = root/f'curves/seed{seed}/{arm}/update918/scores.npz'
        ref = summary['per_seed'][str(seed)][arm]['918']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==ref['receipt']['scores_sha256']
        with np.load(f, allow_pickle=False) as data:
            assert np.array_equal(data['dev_indices'], ix) and len(data['calibration'])==400
            z = np.r_[data['calibration'], data['exact']].astype(float)
            assert np.isfinite(z).all()
            scores[arm] = 1 / (1 + np.exp(-z))
    for arm in ['i1d1','i1d0']:
        scores['semantic+'+arm]=(scores['semantic']+scores[arm])/2
    results[seed]={}
    reference={}
    for arm, prob in scores.items():
        cal, dev=prob[:400],prob[400:]
        real=np.sort(dev[~y]); auc={}
        for role in ['HunyuanVideo','Wan2.1']:
            x=dev[roles==role]; assert len(x)==1000
            auc[role]=float((np.searchsorted(real,x,'left')+np.searchsorted(real,x,'right')).mean()/2/len(real))
        auc['macro']=sum(auc.values())/2
        if '+' not in arm:
            assert abs(auc['macro']-summary['per_seed'][str(seed)][arm]['918']['exact']['macro']['point'])<1e-8
        for alpha in [0.01,0.05]:
            pred=dev>np.sort(cal)[math.ceil((1-alpha)*len(cal))-1]
            if arm=='semantic': reference[alpha]=pred
            auc[str(alpha)]={'fpr':float(pred[~y].mean()), 'recall':float(pred[y].mean()),
                'rescued_vs_semantic':int((y & pred & ~reference[alpha]).sum()),
                'lost_vs_semantic':int((y & ~pred & reference[alpha]).sum())}
        results[seed][arm]=auc
print(json.dumps(results,indent=2))
