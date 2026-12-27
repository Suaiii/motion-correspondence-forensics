"""Fit the same mixed rosters on directly decoded H/W; retain the old fits separately."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from bottleneck_refit import digest, require
from coverage_train import run_train, save_json


def read(f):
    return json.loads(f.read_bytes())


def main(root):
    start = time.monotonic()
    cfg, fix = read(Path('config.json')), read(Path('native.json'))
    a = root/cfg['run']
    native, old = a/fix['extract'],a/'mix1'
    receipt = read(native/'receipt.json')
    require(receipt['verified'] and receipt['settings']==fix and receipt['config']==digest(Path('config.json'))
            and receipt['native']==digest(native/'native.npz') and receipt['reverse_exact']==778, 'replay')
    require(digest(old/'receipt.json')==fix['original_mix'] and
            digest(a/'admit1/receipt.json')==fix['admission'], 'coverage seals')
    with np.load(native/'native.npz') as data:
        units = data['units'].tolist()
        require(units==read(a/'admit1/eligible.json') and len(units)==389,'units')
        names = ['HunyuanVideo','Wan2.1']
        ids = data['ids'].reshape(2,389).tolist()
        groups = {u:[(k,j,ids[r][j]) for r,k in enumerate(names)] for j,u in enumerate(units)}
        maps = dict(zip(names,np.split(data['residual'],2),strict=True))
    runs = run_train(root,cfg,a,Path.cwd(),194,(groups,maps))
    before = read(old/'receipt.json')
    require(runs.keys()==before['runs'].keys() and len(runs)==12, 'fit count')
    for k in runs:
        src = old/(k+'.npz')
        require(digest(src)==before['runs'][k]['model'], 'original model')
        with np.load(src) as orig, np.load(k+'.npz') as revised:
            require(all(np.array_equal(orig[f],revised[f]) for f in ('train','sample_weight')), 'paired')
    save_json(Path('receipt.json'),dict(verified=True,runs=runs,scores=digest(Path('scores.npz')),m=194,
        config=digest(Path('config.json')),native=digest(native/'receipt.json'),old=fix['original_mix'],
        paired=12,script=digest(Path(__file__)),elapsed_s=time.monotonic()-start))
    print('verified',digest(Path('receipt.json')),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
