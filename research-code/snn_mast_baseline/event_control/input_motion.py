"""E1: use low-band block motion to align structural planes before temporal differences."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import av
import numpy as np
import torch
import torch.nn.functional as F

from bottleneck_refit import digest, require
from coverage_train import save_json


class Clips:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        path = Path(row['path'])
        require(digest(path) == row['seal'], 'media or render has changed')
        frames, pts = [], []
        with av.open(str(path)) as clip:
            stream = clip.streams.video[0]
            stream.thread_count = 1
            for j, fr in enumerate(clip.decode(stream)):
                if j not in row['ordinals']:
                    continue
                pts.append(str(fr.pts*fr.time_base))
                x = fr.to_ndarray(format='rgb24')
                if row['source']:
                    require(hashlib.sha256(x.tobytes()).hexdigest()==row['rgb_sha256'][len(pts)-1], 'source RGB')
                frames.append(torch.from_numpy(x))
                if len(frames)==8:
                    break
        require(pts==row['native_pts'] and len(set(pts))==8, 'PTS')
        x = torch.stack(frames).permute(0,3,1,2).float().div_(255)
        x = F.interpolate(x,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
        return row['sample_id'], x.contiguous()


def align(planes, shift):
    n,_,h,w = planes.shape
    v = torch.arange(h,device=planes.device)
    cells = shift.repeat_interleave(16,-1).repeat_interleave(16,-2)
    y = (v[None,:,None]+cells[:,0]).clamp(0,h-1)
    x = (v[None,None,:]+cells[:,1]).clamp(0,w-1)
    ix = (y*w+x).reshape(n,1,h*w)
    return planes.flatten(2).gather(2,ix.expand(n,planes.size(1),h*w)).view_as(planes)


def block_flow(luma,cfg):
    n = len(luma)
    low = F.avg_pool2d(luma.flatten(0,1)[:,None],5,1,2,count_include_pad=False).view(n,8,224,224)
    prev = F.pad(low[:,:-1].reshape(-1,1,224,224),(2,2,2,2),mode='replicate')
    current = low[:,1:].reshape(-1,1,224,224)
    costs, shifts = [], []
    for dy in cfg['offsets']:
        for dx in cfg['offsets']:
            pred = prev[:,:,2+dy:226+dy,2+dx:226+dx]
            costs.append(F.avg_pool2d((current-pred).square(),16,16))
            shifts.append([dy,dx])
    cost = torch.cat(costs,dim=1)
    best, choice = cost.min(1)
    offsets = torch.tensor(shifts,device=luma.device)[choice].permute(0,3,1,2)
    return offsets, best, cost[:,0]


def structural(rgb,cfg):
    n = len(rgb)
    red,green,blue = rgb.unbind(2)
    luma = .299*red + .587*green + .114*blue
    shift, low, zero = block_flow(luma,cfg)
    sham = torch.roll(shift,tuple(cfg['sham_roll']),(-2,-1))
    kernels = rgb.new_tensor([[[0,1,0],[1,-4,1],[0,1,0]],
                              [[-1,0,1],[-2,0,2],[-1,0,1]],
                              [[-1,-2,-1],[0,0,0],[1,2,1]]])
    lap, gx, gy = F.conv2d(luma.reshape(-1,1,224,224),kernels[:,None],padding=1).reshape(n,8,3,224,224).unbind(2)
    edge = (gx.square()+gy.square()+1e-6).sqrt()
    cb,cr = -.169*red-.331*green+.5*blue,.5*red-.419*green-.081*blue
    planes = torch.stack([lap,edge,cb,cr],dim=2)
    earlier = planes[:,:-1].reshape(-1,4,224,224)
    later = planes[:,1:].reshape(-1,4,224,224)

    def aggregate(x):
        diff = (align(earlier,x)-later).abs()
        maps = torch.cat((diff[:,:2],diff[:,2:3]+diff[:,3:4]),1)
        # Match the original 8-time, 5-channel strides for the FP32 joint reduction.
        full = maps.new_zeros(n,8,5,224,224)
        full[:,1:,:3] = maps.view(n,7,3,224,224)
        mass = full[:,:,:3].mean(dim=(2,3,4),keepdim=True)
        normalized = torch.cat([full[:,:,:3]/(mass+1e-6),full[:,:,3:]],dim=2)
        blocks = F.adaptive_avg_pool2d(normalized.flatten(0,1),(14,14))
        return blocks.view(n,8,5,14,14)[:,1:,:3], mass[:,1:].reshape(n,7).mean(1)

    result, factors = {}, []
    for key, off in [('Z',torch.zeros_like(shift)),('E1',shift),('S',sham)]:
        result[key], mass = aggregate(off)
        factors.append(mass)
    factors.extend(q.reshape(n,-1).float().mean(1) for q in
                   (zero,low,shift.ne(0).any(1),shift.ne(sham).any(1)))
    result['stats'] = torch.stack(factors,1)
    return result


def gather(root,cfg,view):
    data = root/cfg['input_run']
    path = data/(view+'.pt')
    require(digest(path)==cfg[view+'_sha256'] and digest(data/'cohort.jsonl')==cfg['cohort_sha256'],view+' seal')
    by_id = {z['sample_id']:z for z in map(json.loads,(data/'cohort.jsonl').open())}
    pack = torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    rows = []
    for r in pack['rows']:
        i = r['sample_id']
        q = dict(by_id[i])
        require(all(q[k]==r[k] for k in ('native_pts','ancestor_id','expected_sha256','label','split')), 'identity')
        q['seal'] = q['expected_sha256']
        q['source'] = view=='clean'
        if view=='crf32':
            marker = data/'render32/clips'/(hashlib.sha256(i.encode()).hexdigest()+'.json')
            z = json.loads(marker.read_bytes())
            require(z['sample_id']==i and z['original']==q['seal'] and z['pts']==q['native_pts']
                    and z['sha256']==r['render']['rendered_sha256'], 'render')
            q['path'], q['seal'] = str(marker.with_suffix('.mp4')), z['sha256']
        rows.append(q)
    return rows,pack['residual']


def replace(x,ids,src,view,variant,cfg):
    report = json.loads((src/'receipt.json').read_bytes())
    require(report['verified'] and report['settings']==cfg and report['script']==digest(Path(__file__)), 'motion source')
    out = x.clone()
    count = 0
    for start in range(0,len(ids),cfg['shard']):
        name = f'{view}_{start}.npz'
        require(digest(src/name)==report['files'][name], 'motion data checksum')
        with np.load(src/name,allow_pickle=False) as pack:
            samples = pack['ids'].tolist()
            require(len(samples)==min(len(ids)-start,cfg['shard']) and samples == ids[start:start+len(samples)],'motion order')
            out[start:start+len(samples),1:,:3] = torch.from_numpy(pack[variant])
            count += len(samples)
    require(count==len(ids) and torch.isfinite(out).all() and (out>=0).all(), 'motion coverage')
    return out


@torch.inference_mode()
def extract(root,cfg):
    import features
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_num_threads(1)
    start = time.monotonic()
    stamp = dict(script=digest(Path(__file__)),settings=cfg,ref=digest(Path(features.__file__)))
    b = cfg['batch_extract']
    shard = cfg['shard']
    dest = root/cfg['run']/'motion2'
    dest.mkdir(exist_ok=True)
    if not (dest/'binding.json').exists():
        save_json(dest/'binding.json',stamp)
    require(json.loads((dest/'binding.json').read_bytes())==stamp, 'frozen extraction')
    files = {}
    for view in cfg['views']:
        rows, raw = gather(root,cfg,view)
        n = len(rows)
        count = 0
        for i in range(0,n,shard):
            seal = dest/f'{view}_{i}.json'
            if not seal.exists():
                break
            prior = json.loads(seal.read_bytes())
            name = seal.with_suffix('.npz').name
            require(prior['sha']==digest(dest/name) and prior['n']==min(n-i,shard), 'previous shard')
            files[name] = prior['sha']
            count += prior['n']
        print(view,'resume',count,n,flush=True)
        buffers = []
        zerr = 0.
        loader = torch.utils.data.DataLoader(Clips(rows[count:]),batch_size=b,shuffle=False,
                                             num_workers=8,prefetch_factor=1)
        for ids, clips in loader:
            size = len(ids)
            require(list(ids)==[r['sample_id'] for r in rows[count:count+size]], 'paired order')
            if size < b:
                clips = torch.cat([clips,clips[-1:].expand(b-size,-1,-1,-1,-1)])
            rgb = features.archive_compatible_rgb(clips.cuda())
            old = features.pixel_residual(rgb)[:size]
            require(torch.equal(old.cpu(),raw[count:count+size,:,:5]),'pixel replay')
            maps = structural(rgb,cfg['e1'])
            err = (maps.pop('Z')[:size]-old[:,1:,:3]).abs().max().item()
            require(err == 0., f'zero motion {err}')
            zerr = max(zerr,err)
            buffers.append({k:v[:size].cpu().numpy() for k,v in maps.items()})
            count += size
            if count%shard and count<n:
                continue
            require(shutil.disk_usage(dest).free>10*(1<<30),'insufficient storage')
            lo = ((count-1)//shard)*shard
            blob = {k:np.concatenate([g[k] for g in buffers]) for k in maps}
            require(all(len(z)==count-lo and np.isfinite(z).all() for z in blob.values()),'shard output')
            name = f'{view}_{lo}.npz'
            np.savez(dest/name,ids=np.array([r['sample_id'] for r in rows[lo:count]]),**blob)
            files[name] = digest(dest/name)
            save_json(dest/f'{view}_{lo}.json',dict(sha=files[name],n=count-lo,zero_max=zerr))
            print(view,count,n,'zero',zerr,'seconds',round(time.monotonic()-start,1),flush=True)
            buffers = []
            zerr = 0.
        require(count==n,'view size')
    save_json(dest/'receipt.json',dict(**stamp,files=files,verified=True,seconds=time.monotonic()-start))
    print('verified',digest(dest/'receipt.json'),flush=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    with (root/'r016_training_20261201/gpu.lock').open('a+b') as gpu:
        fcntl.flock(gpu.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        extract(root,json.loads(Path(sys.argv[2]).read_bytes()))
