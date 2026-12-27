"""Fit M and L only after admission and equal-size control verification."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from bottleneck_refit import digest, require
from coverage_admit import NAMES, candidates
from coverage_train import run_train, save_json


def main(root, config):
    start = time.monotonic()
    torch.set_num_threads(1)
    cfg = json.loads(config.read_bytes())
    dst = root/cfg['run']
    src = dst/'admit1'
    receipt = json.loads((src/'receipt.json').read_bytes())
    require(receipt['verified'] and receipt['script']==digest(Path(__file__).with_name('coverage_admit.py'))
            and digest(src/'eligible.json')==receipt['seals']['eligible.json'], 'admission')
    keys = json.loads((src/'eligible.json').read_bytes())
    require(len(keys)==len(set(keys))==receipt['eligible'] and len(keys)>=cfg['min_groups'],'eligibility')
    m = len(keys)//2
    base = dst/f'p{m}_v2'
    ref = json.loads((base/'receipt.json').read_bytes())
    require(ref['verified'] and ref['m']==m and digest(config)==ref['config'] and digest(base/'scores.npz')==ref['scores']
            and ref['script']==digest(Path(__file__).with_name('coverage_train.py')), 'matched controls')
    _, ids, merged, dense = candidates(root,cfg)
    groups = {k: [] for k in keys}
    matrices = {}
    for role in NAMES:
        idx = [ids[k][role] for k in keys]
        matrices[role] = dense['residual'][idx].numpy()
        for j,(k,i) in enumerate(zip(keys,idx,strict=True)):
            row = dense['rows'][i]
            require(k not in merged and row['ancestor_id']==k and row['generator']==role, 'admitted role')
            groups[k].append((role,j,row['sample_id']))
    work = Path.cwd()
    print('admitted',len(keys),'per added source',m,'small total per class',3*m,flush=True)
    runs = run_train(root,cfg,dst,work,m,(groups,matrices))
    save_json(work/'receipt.json',dict(verified=True,runs=runs,scores=digest(work/'scores.npz'),
              admit=digest(src/'receipt.json'),config=digest(config),script=digest(Path(__file__)),
              control=digest(base/'receipt.json'),m=m,elapsed_s=time.monotonic()-start))
    print('verified',digest(work/'receipt.json'),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
