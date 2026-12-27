"""Post hoc: did R1 learn its training task, then fail to transfer? Locked logits only."""
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np

from bottleneck_audit import Panel, SOURCES, VIEWS, verified, require
from bottleneck_refit import digest
from coverage_train import save_json
from match_pair_review import auc_fake_vs_real, equal_fpr_recall


def main(root, manifest=Path('runs.json')):
    panel = Panel(root)
    meta = {row['sample_id']:row for row in map(json.loads,(root/'snn_event_20261225_v1/data/cohort.jsonl').open())}
    real, pika = [[i for i,q in meta.items() if q['split']=='train' and q['label']==label] for label in (0,1)]
    seen = [i for i,q in meta.items() if q['split']=='development_test' and q['generator']=='pika']
    require(len(real)==len(pika)==6000 and len(seen)==1000, 'sizes')
    def exact(i):
        t = list(map(Fraction,meta[i]['native_pts']))
        return all(t[j]-t[0]==Fraction(j,8) for j in range(8))
    groups = [real,pika,seen,[i for i in panel.dev if not meta[i]['label']]]
    groups.extend([[i for i in panel.dev if meta[i]['generator']==g] for g in SOURCES])
    names = ['train_real','train_pika','seen','dev_real',*SOURCES]
    rates = {k:[sum(map(exact,g)),len(g)] for k,g in zip(names,groups,strict=True)}
    out = {}
    for folder, row in json.loads(manifest.read_bytes()).items():
        path = root/'snn_bottleneck_20261227_v1/control'/folder
        receipt = json.loads(verified(path/'receipt.json',row['sha']).read_bytes())
        if 'runs' not in receipt:
            continue
        with np.load(verified(path/'scores.npz',receipt['scores']),allow_pickle=False) as scores:
            for k in receipt['runs']:
                clean = scores[k+'_clean']
                ids = scores['ids']
                cut = np.sort(panel.align(ids,clean,panel.cal))[-51]
                point = {}
                if k.endswith('_P6') or '_R' in k:
                    point['fit_auc'] = auc_fake_vs_real(panel.align(ids,clean,real),panel.align(ids,clean,pika))
                for v,idx in zip(VIEWS,['ids','cids'],strict=True):
                    values,keys = scores[k+'_'+v],scores[idx]
                    r = panel.align(keys,values,panel.dev)[~panel.fake]
                    f = panel.align(keys,values,seen)
                    point[v] = dict(pika=float(np.mean(f>cut)),equal=equal_fpr_recall(r,f),
                                    auc=auc_fake_vs_real(r,f))
                out[k] = point
    save_json(Path('transfer.json'),dict(script=digest(Path(__file__)),manifest=digest(manifest),
                                         eighth_grid=rates,rows=out))
    print('complete',digest(Path('transfer.json')))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
