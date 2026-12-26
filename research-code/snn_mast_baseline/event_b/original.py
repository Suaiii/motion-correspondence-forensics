"""Original-view producer. One record travels with its own decoded clip and cache row."""
import os
import sys
import json
import time
import hashlib
import fcntl
import subprocess
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction

from base import (CFG, COMMIT, DATA, DEV, HERE, LOCK, ROOT, XC, atomic, check, digest,
                  exclusive, lines, put, read, room, sha, source)

COHORT='74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f'
PHASE='clean'
TMP=DATA/'original'
KEYS=('residual','video','trajectory')
META=('sample_id','ancestor_id','expected_sha256','label','split','generator','real_source')
BATCH=8
SHARD=512


def select():
    check(sha(DATA/'cohort.jsonl')==COHORT==read(DATA/'survey/admission.ready.json')['cohort_sha256'],'cohort')
    docs=lines(DATA/'cohort.jsonl')
    check(len(docs)==len({r['ancestor_id'] for r in docs})==len({r['sample_id'] for r in docs})==23557,
          'cohort uniqueness')
    pool=defaultdict(list)
    for r in docs:
        check(not r['content_excluded'] and not r['reject'] and r['label']==int(source(r)!='kinetics400'),
              'wrong selected row')
        pool[source(r)].append(r)
    first=[]
    for name in sorted(pool):
        order=sorted(pool[name],key=lambda r:digest('evt1:feature:'+r['sample_id']))
        first.extend(order[:24 if name in CFG['split'] else 8])
    keys={r['sample_id'] for r in first}
    check(len(keys)==128,'pilot strata')
    return first+[r for r in docs if r['sample_id'] not in keys]


def cpu_setup(_):
    import torch
    torch.set_num_threads(1)


def decode_one(row):
    import av
    import torch
    from torch.nn import functional as F
    check(sha(row['path'])==row['expected_sha256'],'media changed')
    pts=[]
    sampled=[]
    with av.open(row['path']) as c:
        stream=c.streams.video[0]
        stream.thread_count=1
        for i,fr in enumerate(c.decode(stream)):
            if i not in row['ordinals']:
                continue
            pts.append(str(fr.pts*fr.time_base))
            x=fr.to_ndarray(format='rgb24')
            check(hashlib.sha256(x.tobytes()).hexdigest()==row['rgb_sha256'][len(pts)-1], 'wrong RGB')
            sampled.append(torch.from_numpy(x))
            if len(pts)==8:
                break
    check(len(pts)==8 and pts==row['native_pts'],'wrong source times')
    pixels=torch.stack(sampled).permute(0,3,1,2).float().div_(255)
    pixels=F.interpolate(pixels,size=(224,224),mode='bilinear',align_corners=False,antialias=True)
    # Keep metadata embedded with each worker result; never join by completion order.
    return row['sample_id'],pixels.contiguous()


class Clips:
    def __init__(self,rows):
        self.rows=rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,k):
        return decode_one(self.rows[k])


def loader(rows):
    from torch.utils.data import DataLoader
    return DataLoader(Clips(rows),batch_size=BATCH,shuffle=False,num_workers=CFG['workers'],
                      prefetch_factor=2,worker_init_fn=cpu_setup,pin_memory=True,
                      multiprocessing_context='forkserver',drop_last=False)


def frame_metadata(x,rows):
    import torch
    diff=x.diff(dim=1).abs().mean((2,3,4))
    duplicate=torch.zeros((len(x),),dtype=torch.bool)
    # Quantities are descriptive only. No rejection based on visual content.
    for i in range(1,8):
        duplicate |= (x[:,i,None]==x[:,:i]).flatten(2).all(2).any(1)
    dark=(x.mean(2)<16/255).float()
    border=torch.cat((dark[:,:,:16,:].flatten(2),dark[:,:,-16:,:].flatten(2),
                      dark[:,:,16:-16,:16].flatten(2),dark[:,:,16:-16,-16:].flatten(2)),2)
    darkgap=border.mean((1,2))-dark[:,:,16:-16,16:-16].mean((1,2,3))
    return [dict(**{k:r[k] for k in META},condition=PHASE,native_pts=r['native_pts'],
                 repeated_native=len(set(r['rgb_sha256']))<8,repeated_224=bool(duplicate[i]),
                 mean_motion=float(diff[i].mean()),max_change=float(diff[i].max()),
                 dark_border_gap=float(darkgap[i]),cut_proxy=bool(diff[i].max()>.25))
            for i,r in enumerate(rows)]


def forward(model,x):
    import torch
    from features import archive_compatible_rgb, encode
    n=len(x)
    if n<BATCH:
        x=torch.cat([x,x[-1:].expand(BATCH-n,-1,-1,-1,-1)])
    result=encode(model,archive_compatible_rgb(x.cuda(non_blocking=True)))
    return {k:result[k][:n].cpu().contiguous() for k in KEYS}


def validate(batch,rows):
    import torch
    check(len(batch['rows'])==len(rows),'count')
    for r,s in zip(batch['rows'],rows,strict=True):
        check(all(s[k]==r[k] for k in META) and r['condition']==PHASE and r['native_pts']==s['native_pts'],
              'wrong row, split, label or condition')
    for key,shape in zip(KEYS,[(8,7,14,14),(512,),(16,)]):
        tensor=batch[key]
        check(tensor.dtype==torch.float32 and tuple(tensor.shape)==(len(rows),*shape) and
              tensor.device.type=='cpu' and torch.isfinite(tensor).all().item(),'tensor '+key)
    z=batch['residual']
    check(z.min()>=0 and not torch.count_nonzero(z[:,0]) and
          not torch.count_nonzero(z[:,1,4]) and not torch.count_nonzero(z[:,1,6]),'padding or sign')


def pack(batches):
    import torch
    return dict(rows=[r for b in batches for r in b['rows']],
                **{k:torch.cat([b[k] for b in batches]) for k in KEYS})


def emit(tgt,rec):
    import torch
    room(sum(x.numel()*x.element_size() for k,x in rec.items() if k in KEYS)+32*2**20)
    with atomic(tgt) as f:
        torch.save(rec,f)


def reload(tgt,rows):
    import torch
    rec=torch.load(tgt,map_location='cpu',weights_only=True,mmap=True)
    for start in range(0,len(rows),512):
        sl=slice(start,start+512)
        validate({k:v[sl] for k,v in rec.items()},rows[sl])
    return rec


def replay(model,batch,docs,indices):
    import torch
    from features import decode
    for start in indices:
        subset=docs[start:start+BATCH]
        source_pixels=[]
        for r in subset:
            x,pts=decode(r['path'])
            check(pts==r['native_pts'],'replay timestamps')
            source_pixels.append(x)
        encoded=forward(model,torch.stack(source_pixels))
        for k in KEYS:
            check(torch.equal(batch[k][start:start+BATCH],encoded[k]),f'replay mismatch {k} at {start}')
    return sum(len(docs[i:i+BATCH]) for i in indices)


def get_model():
    import torch
    from features import load_backbone, REVISION
    check(sha(HERE.parent/'features.py')==CFG['features_sha256'] and REVISION==CFG['xclip_revision'],
          'feature recipe mismatch')
    check(sha(XC/'model.safetensors')==CFG['xclip_sha256'],'X-CLIP mismatch')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_device(0)
    model=load_backbone(str(XC),'cuda:0')
    check(not model.training and all(not p.requires_grad for p in model.parameters()), 'not frozen')
    return model


def run():
    import torch
    start=time.monotonic()
    docs=select()
    version=dict(commit=COMMIT,cohort=COHORT,script=sha(HERE/'original.py'),weights=CFG['xclip_sha256'],
                 features=CFG['features_sha256'],batch=BATCH,torch=str(torch.__version__))
    TMP.mkdir(exist_ok=True)
    if (TMP/'identity.json').exists():
        check(read(TMP/'identity.json')==version,'original version conflict')
    else:
        put(TMP/'identity.json',version)
    model=get_model()
    intervals=[(0,128)]+[(s,min(s+SHARD,len(docs))) for s in range(128,len(docs),SHARD)]
    done=0
    pieces=[]
    clock=time.monotonic()
    for lo,hi in intervals:
        marker=TMP/f'{lo}.json'
        if not marker.exists():
            break
        path=TMP/f'{lo}.pt'
        seal=read(marker)
        check(seal['sha256']==sha(path) and seal['version']==version and seal['n']==hi-lo,
              'wrong saved shard')
        pieces.append(reload(path,docs[lo:hi]))
        done=hi
    resumed=done
    if done<len(docs):
        batches=[]
        lo,hi=intervals[len(pieces)]
        for ids,x in loader(docs[done:]):
            rows=docs[done:done+len(ids)]
            check(list(ids)==[r['sample_id'] for r in rows],'misordered decode')
            feat=forward(model,x)
            batches.append(dict(rows=frame_metadata(x,rows),**feat))
            done+=len(ids)
            if done!=hi:
                continue
            batch=pack(batches)
            validate(batch,docs[lo:hi])
            path=TMP/f'{lo}.pt'
            emit(path,batch)
            saved=reload(path,docs[lo:hi])
            check(all(torch.equal(saved[k],batch[k]) for k in KEYS),'cache write mismatch')
            n_tested=replay(model,saved,docs[lo:hi],list(range(0,hi-lo,BATCH)) if lo==0 else [0])
            pieces.append(saved)
            elapsed=time.monotonic()-clock
            rate=(done-resumed)/elapsed
            record=dict(version=version,sha256=sha(path),n=hi-lo,tested=n_tested,completed=done,
                        seconds=time.monotonic()-start,examples_per_sec=rate,eta_s=(len(docs)-done)/rate,
                        peak_allocated=torch.cuda.max_memory_allocated(),free=room())
            put(TMP/f'{lo}.json',record)
            put(TMP/'original.progress.json',record)
            print('clean',done,len(docs),round(rate,2),'clips/s','eta',round(record['eta_s']),
                  'peak bytes',record['peak_allocated'],'free',record['free'],flush=True)
            batches=[]
            if done<len(docs):
                lo,hi=intervals[len(pieces)]
    check(done==len(docs) and len(intervals)==len(pieces),'incomplete')
    result=pack(pieces)
    target=DATA/'clean.pt'
    emit(target,result)
    checked=reload(target,docs)
    check(checked['rows']==result['rows'] and all(torch.equal(checked[k],result[k]) for k in KEYS),
          'release round trip')
    final_replay=replay(model,checked,docs,list(range(0,128,BATCH))+[(len(docs)//BATCH)*BATCH])
    check(sha(DATA/'cohort.jsonl')==COHORT,'changed cohort')
    rec=dict(**version,sha256=sha(target),n=len(docs),verified=True,view='clean',
             tested_shards=sum(read(TMP/f'{s}.json')['tested'] for s,_ in intervals),
             final_replayed=final_replay,seconds=time.monotonic()-start,resumed=resumed,
             peak_allocated=torch.cuda.max_memory_allocated(),free=room())
    put(DATA/'clean.ready.json',rec)
    print(json.dumps(rec),flush=True)


if __name__=='__main__':
    sys.path.insert(0,str(HERE.parent))
    with exclusive('original'):
        check(not (DATA/'clean.ready.json').exists(),'clean already sealed')
        with LOCK.open('rb') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],
                                         text=True).splitlines()[0].strip()
            check(uuid not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
                  '--format=csv,noheader'],text=True).splitlines(),'GPU already occupied')
            os.environ.update(CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                              OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
            import torch
            with torch.inference_mode():
                run()
