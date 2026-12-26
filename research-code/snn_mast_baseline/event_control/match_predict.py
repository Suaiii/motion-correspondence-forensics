"""Inference for a fixed 17-level event encoder plus a trained relation readout.

Cache input is *only* [8,7,14,14] nonnegative pre-write grids in the archived
feature convention. Video inference reads the first native 7/8 s via features.py.
No calibration, label, provenance or reference video is needed to score a clip.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parents[2]/'research/records/2026-12-26-snn-event-match/inference/d_count_v1.json'


def relations(x):
    z = x.reshape(len(x),8,7,196)
    center = z.mean(3,keepdims=True)
    sd = z.std(3,keepdims=True)
    out = [np.concatenate((center,sd),axis=2).reshape(len(x),112)]
    for unit in (1.,np.sqrt(sd**2+.02**2)):
        a = ((z-center)/unit)[:,2:].reshape(len(x),6,7,14,14)
        # Training order: same site, later time, lower row, right column.
        for left,right in [(a,a),(a[:,:-1],a[:,1:]),(a[...,:-1,:],a[...,1:,:]),
                           (a[...,:-1],a[...,1:])]:
            l,r = (v.reshape(*v.shape[:3],-1) for v in (left,right))
            prod = l@r.swapaxes(-1,-2)/l.shape[-1]
            out.extend((prod.mean(1).reshape(len(x),49),prod.std(1).reshape(len(x),49)))
    return np.column_stack(out)


def spikes(raw):
    x = np.asarray(raw,np.float64)
    if x.ndim==4:
        x = x[None]
    if x.shape[1:]!=(8,7,14,14) or len(x)==0 or not np.isfinite(x).all() or x.min()<0:
        raise ValueError('Expected finite nonnegative [B,8,7,14,14] raw grids')
    if np.any(x[:,0]) or np.any(x[:,1,(4,6)]):
        raise ValueError('Invalid event padding; pass residuals before spike mapping')
    out = np.empty(x.shape,np.uint8)
    residual = 0.
    for t in range(8):
        charge = 16*x[:,t]/(1.+x[:,t])+.5*residual
        out[:,t] = np.floor(charge+.5).clip(0,16).astype(np.uint8)
        residual = charge-out[:,t]
    return out


def predict(raw,weights):
    if weights['method']!='bank4/D_count' or weights['operator']!='>':
        raise ValueError('Unknown model convention')
    mean,scale,w = [np.asarray(weights[k],np.float64) for k in ('mean','scale','weights_bias')]
    if mean.shape!=scale.shape or mean.shape!=(896,) or w.shape!=(897,) or not np.all(scale>=1e-6):
        raise ValueError('Invalid model dimensions or scales')
    features = relations(spikes(raw)/16.)
    z = np.einsum('ij,j->i',(features-mean)/scale,w[:-1],optimize=False)+w[-1]
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite output')
    return z


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2<<20),b''):
            h.update(block)
    return h.hexdigest()


def video(path,checkpoint,device,weights):
    import torch
    sys.path.insert(0,str(HERE.parent))
    import features
    if (digest(checkpoint/'model.safetensors')!=weights['xclip_sha256'] or
        digest(HERE.parent/'features.py')!=weights['features_sha256']):
        raise ValueError('Incompatible frozen feature recipe or backbone')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest')
    rgb,times = features.decode(str(path))
    with torch.inference_mode():
        model = features.load_backbone(str(checkpoint),device)
        batch = rgb[None].expand(8,-1,-1,-1,-1).contiguous().to(device)
        x = features.encode(model,features.archive_compatible_rgb(batch))['residual']
        return x[:1].cpu().numpy(),times


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument('--npy',type=Path,help='one 8x7x14x14 or a batch, raw seven grids')
    inp.add_argument('--video',type=Path)
    parser.add_argument('--checkpoint',type=Path,help='local X-CLIP directory (required for video only)')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--model',type=Path,default=WEIGHTS)
    args = parser.parse_args()
    weights = json.loads(args.model.read_bytes())
    times = None
    if args.video:
        if not args.checkpoint:
            parser.error('--video needs --checkpoint')
        raw,times = video(args.video,args.checkpoint,args.device,weights)
    else:
        raw = np.load(args.npy,allow_pickle=False,mmap_mode='r')
        if raw.ndim==4:
            raw = raw[None]
    if raw.ndim!=5 or not len(raw):
        parser.error('empty or invalid sample array')
    for start in range(0,len(raw),64):
        for i,z in enumerate(predict(raw[start:start+64],weights),start):
            print(json.dumps(dict(index=i,logit=float(z),native_pts=times,
                 threshold=weights['cut_5'],flagged=bool(z>weights['cut_5'])),allow_nan=False))


if __name__=='__main__':
    cli()
