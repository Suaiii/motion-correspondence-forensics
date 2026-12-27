"""Rebuild admitted H/W training events from original bytes using the K400/Pika pipeline."""
import fcntl
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import features
from bottleneck_refit import digest, require, SEALS
from coverage_admit import candidates, NAMES
from coverage_train import save_json
from input_motion import Clips


def read(path):
    return json.loads(path.read_bytes())


def roster(root, cfg, fix):
    a = root/cfg['run']
    src = a/'admit1'
    require(digest(src/'receipt.json')==fix['admission'], 'admission')
    seals = read(src/'receipt.json')['seals']
    require(all(digest(src/f)==sha for f,sha in seals.items()), 'prior roster')
    units = read(src/'eligible.json')
    require(len(set(units))==len(units)==fix['units'], 'unit count')
    trace = {r['sample_id']:r['rgb_sha256'] for r in read(src/'new.json')}
    original, _, _, _ = candidates(root,cfg)
    tagged = {(r['ancestor_id'], r['generator']):r for r in original}
    out = []
    for role in NAMES:
        for u in units:
            row = tagged[u,role]
            pts = [Fraction(row['stream']['time_base'])*j for j in row['dense_pts']]
            require(len(pts)==8 and all(t-pts[0]==Fraction(j,8) for j,t in enumerate(pts)), 'native grid')
            out.append(dict(row, native_pts=list(map(str,pts)),ordinals=row['dense_ordinals'],
                            rgb_sha256=trace[row['sample_id']],source=True,seal=row['expected_sha256']))
    return out, units


def anchors(root, fix):
    data = root/'snn_event_20261225_v1/data'
    require(all(digest(data/k)==SEALS['data/'+k] for k in ('cohort.jsonl','clean.pt')), 'anchor seals')
    rows = list(map(json.loads,(data/'cohort.jsonl').open()))
    panel = [dict(r,source=True,seal=r['expected_sha256']) for y in (0,1)
             for r in [r for r in rows if r['split']=='train' and r['label']==y][:fix['compare_per_source']]]
    obj = torch.load(data/'clean.pt',weights_only=True,mmap=True,map_location='cpu')
    index = {r['sample_id']:j for j,r in enumerate(obj['rows'])}
    return panel, obj['residual'][[index[r['sample_id']] for r in panel]]


@torch.inference_mode()
def extract(net, rows, batch):
    out = []
    for ids,x in torch.utils.data.DataLoader(Clips(rows),batch_size=batch,shuffle=False,num_workers=4):
        require(list(ids)==[r['sample_id'] for r in rows[len(out)*batch:len(out)*batch+len(ids)]], 'bound batch')
        if len(x)<batch:
            x = torch.cat([x,x[-1:].expand(batch-len(x),-1,-1,-1,-1)])
        z = features.encode(net,features.archive_compatible_rgb(x.cuda()))['residual']
        out.append(z[:len(ids)].cpu().contiguous())
    return torch.cat(out)


def main(root):
    start = time.monotonic()
    cfg, fix = read(Path('config.json')), read(Path('native.json'))
    xc = root.parent/'cache/xclip-base-patch16-d6184e3'
    require(digest(xc/'model.safetensors')==cfg['xclip_sha256'] and
            digest(Path(features.__file__))==fix['features_sha256'], 'frozen X-CLIP and features')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest')
    net = features.load_backbone(str(xc),'cuda:0')
    checks, ref = anchors(root,fix)
    z = extract(net,checks,fix['batch'])
    require(len(z)==16 and torch.equal(z,ref), f'anchor error {(z-ref).abs().max()}')
    print('K400/Pika exact',len(z),flush=True)
    rows,units = roster(root,cfg,fix)
    x = extract(net,rows,fix['batch'])
    path = Path('native.npz')
    ids = [r['sample_id'] for r in rows]
    require(len(set(ids))==len(x)==778 and torch.isfinite(x).all(),'complete')
    np.savez(path,ids=ids,units=units,residual=x.numpy())
    print('saved',len(x),flush=True)
    replay = extract(net,rows[::-1],fix['batch'])
    with np.load(path,allow_pickle=False) as data:
        require(data['ids'].tolist()==ids and np.array_equal(data['residual'][::-1],replay.numpy()),'reverse pass')
    save_json(Path('receipt.json'),dict(verified=True,script=digest(Path(__file__)),settings=fix,rows=len(x),
              anchors=len(z),reverse_exact=len(replay),config=digest(Path('config.json')),native=digest(path),
              seconds=time.monotonic()-start))
    print('verified',digest(Path('receipt.json')),flush=True)


if __name__=='__main__':
    r = Path(sys.argv[1])
    with (r/'r016_training_20261201/gpu.lock').open('a+b') as gpu:
        fcntl.flock(gpu.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(r)
