"""Frozen clean-only experts for one eight-sample clip, including score-level fusion."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import match_predict as counts

WEIGHTS = counts.WEIGHTS.with_name('trace_v1.json')


def feature(raw):
    s = counts.spikes(raw)/16.
    blocks = [counts.relations(s)]
    z = s[:,2:].reshape(len(s),6,7,196)
    u = z-z.mean(axis=-1,keepdims=True)
    for a in [u,u/np.sqrt(z.var(axis=-1,keepdims=True)+.02**2)]:
        memory = []
        for end in range(1,6):
            w = 2.**np.arange(end)
            memory.append(np.einsum('i,bich->bch',w/w.sum(),a[:,:end]))
        hist = np.stack(memory,1)
        delta = a[:,1:]-hist
        for y in [delta,hist]:
            cross = (delta@y.swapaxes(-1,-2)/196.).reshape(len(s),5,49)
            blocks.extend([cross.mean(1),cross.std(1)])
    return np.column_stack(blocks)


def score(x,model):
    m,s,w = [np.asarray(a,dtype=np.float64) for a in model]
    if x.ndim!=2 or x.shape[1:]!=m.shape or s.shape!=m.shape or w.shape!=(len(s)+1,) or not np.all(s>=1e-6):
        raise ValueError('Invalid expert parameters or input shape')
    z = np.einsum('ij,j->i',(x-m)/s,w[:-1],optimize=False)+w[-1]
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite score')
    return z


def predict(raw,weights,video=None):
    if weights['method']!='balance1/D_trace_rare' or weights['operator']!='>':
        raise ValueError('Unknown detector specification')
    scores = {'temporal':score(feature(raw),weights['temporal'])}
    if video is not None:
        v = np.asarray(video,dtype=np.float64).reshape(-1,512)
        if len(v)!=len(scores['temporal']):
            raise ValueError('Different number of residual and semantic rows')
        scores['semantic'] = score(v,weights['semantic'])
        def standard(k):
            m,s = weights['calibration'][k]
            if s<1e-6:
                raise ValueError('Invalid standardization')
            return (scores[k]-m)/s
        scores['fusion'] = .5*(standard('semantic')+standard('temporal'))
    return scores


class Video:
    def __init__(self,checkpoint,device,weights):
        import torch
        sys.path.insert(0,str(counts.HERE.parent))
        import features
        if (counts.digest(checkpoint/'model.safetensors')!=weights['xclip_sha256'] or
            counts.digest(counts.HERE.parent/'features.py')!=weights['features_sha256']):
            raise ValueError('Incompatible frozen weights or input recipe')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.set_float32_matmul_precision('highest')
        self.device = device
        self.backbone = features.load_backbone(str(checkpoint),device)

    def __call__(self,path):
        import features
        rgb,pts = features.decode(str(path))
        batch = rgb[None].expand(8,-1,-1,-1,-1).contiguous().to(self.device)
        x = features.encode(self.backbone,features.archive_compatible_rgb(batch))
        return x['residual'][:1].cpu().numpy(),x['video'][:1].cpu().numpy(),pts


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument('--video',type=Path,nargs='+')
    args.add_argument('--npy',type=Path,help='pre-write grids [8,7,14,14] or [B,8,7,14,14], temporal only')
    parser.add_argument('--checkpoint',type=Path,help='frozen X-CLIP directory')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--model',type=Path,default=WEIGHTS)
    parser.add_argument('--target',choices=['5','1'],default='5',help='clean calibration target FPR (%)')
    a = parser.parse_args()
    model = json.loads(a.model.read_bytes())
    def report(index,scores,pts=None):
        row = dict(index=index,pts=pts,calibration_target_pct=int(a.target))
        for k,z in scores.items():
            cut = model['cuts'][k][0 if a.target=='5' else 1]
            row[k] = dict(score=float(z),threshold=cut,flagged=bool(z>cut))
        print(json.dumps(row,allow_nan=False))
    if a.video:
        if not a.checkpoint:
            parser.error('--video requires --checkpoint')
        reader = Video(a.checkpoint,a.device,model)
        for i,path in enumerate(a.video):
            raw,v,pts = reader(path)
            report(i,{k:z[0] for k,z in predict(raw,model,v).items()},pts)
    else:
        raw = np.load(a.npy,allow_pickle=False,mmap_mode='r')
        if raw.ndim==4:
            raw = raw[None]
        if raw.ndim!=5 or not len(raw):
            parser.error('empty or invalid grid')
        for start in range(0,len(raw),64):
            output = predict(raw[start:start+64],model)['temporal']
            for i,z in enumerate(output,start):
                report(i,{'temporal':z})


if __name__=='__main__':
    cli()
