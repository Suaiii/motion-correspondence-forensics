"""CPU spot check of polarity1 from sealed media; validate IDs, inputs, and ON/OFF algebra.

No new fitting. Uses the same PyAV/CPU resizer as the data contract but rebuilds
innovations, spiking, pooling, and all relationship features in NumPy.
"""
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'event_a'))
import match_bank_check as audit
from common import ROOT, check, digest, free, pin, read, sha, snapshot

DATA = ROOT / 'data'
DEST = audit.OUT.parent / 'polarity1'
ARMS = ('D','Z','H','F','A')
COHORT = '74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f'
# FP32 CUDA vs CPU can straddle hard thresholds. Report maxima, not bitwise parity.
LIMITS = dict(rate=1.e-4, cov=5.e-5, corr=4.e-3, raw=5.e-5, activity=5.e-5)
N_CLEAN = 23557
N_CRF32 = 10544
REAL = 'kinetics400'


def _neighbor_mean(y):
    """3x3 valid-neighbor mean, excluding image padding."""
    padded = np.pad(y, ((0,0),(1,1),(1,1)), mode='constant')
    total = np.zeros_like(y)
    count = np.zeros(y.shape[-2:],dtype=np.float32)
    height,width = y.shape[-2:]
    for dy in range(3):
        for dx in range(3):
            total += padded[:,dy:dy+height,dx:dx+width]
            valid = np.zeros((height,width),dtype=np.float32)
            y0,y1=max(0,1-dy),min(height,height+1-dy)
            x0,x1=max(0,1-dx),min(width,width+1-dx)
            valid[y0:y1,x0:x1] = 1.
            count += valid
    return total/count[None]


def innovations(rgb):
    """Independent NumPy implementation of the fixed two-plane pixel innovation."""
    check(rgb.shape == (8,3,224,224) and rgb.dtype == np.float32 and np.isfinite(rgb).all(),
          'bad RGB input')
    r,g,b = rgb[:,0],rgb[:,1],rgb[:,2]
    y = np.float32(.299)*r + np.float32(.587)*g + np.float32(.114)*b
    low = _neighbor_mean(y)
    return np.stack((np.diff(np.log(y+np.float32(.05)),axis=0)/np.float32(.12),
                     np.diff(y-low,axis=0)/np.float32(.025)),axis=1)


def spike(d,arm,cfg):
    check(arm in ('D','Z','F','H') and d.shape == (7,2,224,224), 'bad spike input')
    history = arm in ('D','H')
    e = np.zeros_like(d[0])
    parts = []
    for x in d:
        q = x+np.float32(cfg['leak'])*e if history else x
        if arm in ('D','Z'):
            s = np.clip(np.trunc(q),-cfg['max'],cfg['max'])
        elif arm == 'H':
            s = np.where(np.abs(q)>=1.,np.clip(q,-cfg['max'],cfg['max']),0.)
        else:
            s = np.clip(q,-cfg['max'],cfg['max'])
        if history:
            e = np.clip(q-s,-1.,1.)
        parts.append(s/np.float32(cfg['max']))
    z = np.stack(parts,axis=0)
    return np.concatenate((np.maximum(z,0.),np.maximum(-z,0.)),axis=1).astype(np.float32)


def _products(a):
    """Time mean/std of four same-time, temporal, horizontal, and vertical products."""
    out = []
    pairs = ((a,a),(a[:-1],a[1:]),(a[:,:,:,:-1],a[:,:,:,1:]),
             (a[:,:,:-1,:],a[:,:,1:,:]))
    for left,right in pairs:
        l = left.reshape(left.shape[0],left.shape[1],-1)
        r = right.reshape(right.shape[0],right.shape[1],-1)
        z = np.matmul(l,np.swapaxes(r,1,2))/np.float32(l.shape[-1])
        z = z.astype(np.float64)
        out.extend((z.mean(axis=0).ravel(),z.std(axis=0).ravel()))
    return np.concatenate(out)


def describe(p,cfg):
    """Same dimensions/order as match_polarity.describe, independently in NumPy."""
    t,c,h,w = p.shape
    check(t==7 and h==w==224 and c in (2,4) and np.isfinite(p).all(),'bad spike maps')
    x = p.reshape(t,c,14,16,14,16).mean(axis=(3,5),dtype=np.float32)
    mu = x.mean(axis=(-1,-2),keepdims=True,dtype=np.float32)
    sd = np.sqrt(np.mean(np.square(x-mu),axis=(-1,-2),keepdims=True,dtype=np.float32))
    centered = x-mu
    norm = centered/np.sqrt(np.square(sd)+np.float32(cfg['floor']**2))
    rate = np.concatenate((mu,sd),axis=1).ravel()
    features = np.concatenate((rate,_products(centered),_products(norm),_products(p)))
    expected = 2*t*c+24*c*c
    check(features.shape==(expected,) and np.isfinite(features).all(),'bad relationship readout')
    return dict(rate=features[:2*t*c],
                cov=features[2*t*c:2*t*c+8*c*c],
                corr=features[2*t*c+8*c*c:2*t*c+16*c*c],
                raw=features[2*t*c+16*c*c:])


def all_features(rgb,cfg):
    d = innovations(rgb)
    result = {}
    for arm in ('D','Z','H','F'):
        p = spike(d,arm,cfg)
        result[arm] = describe(p,cfg)
        if arm=='D':
            result['A'] = describe(p[:,:2]+p[:,2:],cfg)
            result['activity'] = np.stack(((p!=0).mean((0,2,3)),
                                           (p==1).mean((0,2,3)),
                                           p.mean((0,2,3))),axis=0).astype(np.float32)
    return result


def sample_ids(clean,other,source):
    """Choose deterministic per-source development pairs plus three clean-only controls."""
    paired = set(other)
    choose = lambda ids: min(ids,key=lambda sid:digest(('polarity1:cpu:'+sid).encode()))
    selected = {}
    for name in (*audit.HELD,REAL,'pika','WildScrape'):
        candidates = [sid for sid in paired if source[sid]==name]
        check(candidates, 'missing paired source '+name)
        selected['development/'+name] = choose(candidates)
    for tag,split,name in (('calibration_real','calibration',REAL),
                           ('train_real','train',REAL),('train_pika','train','pika')):
        candidates = [sid for sid,row in clean.items()
                      if row['split']==split and source[sid]==name]
        check(candidates,'missing clean-only sample '+tag)
        selected[tag] = choose(candidates)
    return selected


def validate_stamp():
    import match_polarity_input as producer

    source = read(DEST/'source.json')
    features = read(DEST/'features.json')
    base = producer.version()
    expected = '7ed3d80ea6a302df99be3490c9bec4defd88226c'
    release = DEST.parent/'code'/expected
    script = release/'src/research-code/snn_mast_baseline/event_control/match_polarity_input.py'
    check(source['commit']==expected and sha(release/'code.tar')==source['archive']
          and sha(script)==sha(Path(producer.__file__)), 'extraction archive')
    check(all(source.get(k)==v for k,v in base.items() if k not in ('commit','archive')),
          'feature recipe or parent version')
    checks = {'protocol':sha(audit.DOC/'POLARITY.md'),
              'settings':sha(audit.DOC/'polarity.json'),
              'kernel':sha(Path(__file__).resolve().with_name('match_polarity.py'))}
    for key,value in checks.items():
        check(source.get(key)==value,f'source binding {key}')
    check(source.get('caches')=={'clean':read(DATA/'clean.ready.json')['sha256'],
                                 'crf32':read(DATA/'crf32.ready.json')['sha256']},
          'input cache seals')
    check(features.get('verified') is True and features.get('pixel_exact')==[N_CLEAN,N_CRF32] and
          all(features.get(k)==v for k,v in source.items()),'feature release stamp')
    return source,features


def validate_shards(rows,view,stamp,files):
    rows = list(rows.values())
    path = DEST/view
    starts = list(range(0,len(rows),512))
    check(set(files)=={str(s) for s in starts},view+' shard list')
    total = 0
    maxima = defaultdict(float)
    identity = {'ids':0,'ancestors':0,'finite':0}
    for start in starts:
        part = rows[start:start+512]
        marker = read(path/f'{start}.json')
        blob = path/f'{start}.npz'
        check(marker.get('version')==stamp and marker.get('n')==len(part) and
              marker.get('sha256')==files[str(start)]==sha(blob),view+' shard seal')
        with np.load(blob,allow_pickle=False) as z:
            expected_keys = {'sample_id','ancestor_id',*ARMS,'activity'}
            check(set(z.files)==expected_keys,view+' NPZ fields')
            check(z['sample_id'].tolist()==[r['sample_id'] for r in part],'sample order')
            check(z['ancestor_id'].tolist()==[r['ancestor_id'] for r in part],'ancestor order')
            identity['ids'] += len(z['sample_id'])
            identity['ancestors'] += len(set(z['ancestor_id'].tolist()))
            for arm,width in [('D',440),('Z',440),('H',440),('F',440),('A',124)]:
                x = z[arm]
                check(x.shape==(len(part),width) and np.isfinite(x).all(),view+' '+arm+' shape/finite')
                identity['finite'] += len(x)
            act = z['activity']
            check(act.shape==(len(part),3,4) and np.isfinite(act).all() and
                  (act>=0).all() and (act<=1).all(),view+' activity')
            check((act[:,1]<=act[:,2]+2.e-6).all() and (act[:,2]<=act[:,0]+2.e-6).all(),
                  view+' activity ordering')
            # D's uncentred same-pixel products for each plane and opposite polarities are zero.
            raw = z['D'][:,312:328].reshape(len(part),4,4)
            zeros = np.max(np.abs(raw[:,[0,2,1,3],[2,0,3,1]]))
            maxima['opposite'] = max(maxima['opposite'],float(zeros))
            check(zeros<1.e-8,'opposite polarity product')
            d_rate = z['D'][:,:56].reshape(len(part),7,8)
            a_rate = z['A'][:,:28].reshape(len(part),7,4)
            d_mu = d_rate[:,:,:4]
            a_mu = a_rate[:,:,:2]
            summed = np.stack((d_mu[:,:,0]+d_mu[:,:,2],d_mu[:,:,1]+d_mu[:,:,3]),axis=2)
            check(np.max(np.abs(summed-a_mu))<2.e-6,'D to A rate identity')
            check(np.max(np.abs(d_mu.mean(axis=1)-act[:,2]))<2.e-6,'activity to pooled rate')
        total += len(part)
    check(total==len(rows) and identity['ids']==identity['ancestors']==total,
          view+' aggregate coverage')
    return dict(n=total,shards=len(starts),unique_ids=identity['ids'],
                unique_ancestors=identity['ancestors'],finite_arrays=identity['finite'],
                opposite_polarity_max=maxima['opposite'])


def replay_samples(selected,clean,other,source,cfg):
    maxima = defaultdict(float)
    by_view = {}
    for view,rows in (('clean',clean),('crf32',other)):
        ids = [sid for tag,sid in selected.items()
               if tag.startswith('development/') or view=='clean']
        index = {sid:i for i,sid in enumerate(rows)}
        report = {}
        for sid in ids:
            check(sid in index,view+' sample absent')
            row = rows[sid]
            rgb = decode(row,view)
            rebuilt = all_features(rgb,cfg)
            shard_start = (index[sid]//512)*512
            with np.load(DEST/view/f'{shard_start}.npz',allow_pickle=False) as z:
                local = index[sid]-shard_start
                for arm in ARMS:
                    for segment,actual in rebuilt[arm].items():
                        # Segment slices depend on the arm's channel count.
                        c = 2 if arm=='A' else 4
                        rate_end = 14*c
                        ends = {'rate':(0,rate_end),'cov':(rate_end,rate_end+8*c*c),
                                'corr':(rate_end+8*c*c,rate_end+16*c*c),
                                'raw':(rate_end+16*c*c,rate_end+24*c*c)}
                        lo,hi = ends[segment]
                        delta = float(np.max(np.abs(actual-z[arm][local,lo:hi])))
                        maxima[f'{arm}/{segment}'] = max(maxima[f'{arm}/{segment}'],delta)
                        check(delta<=LIMITS[segment],f'{view} {arm}/{segment} CPU replay tolerance')
                delta = float(np.max(np.abs(rebuilt['activity']-z['activity'][local])))
                maxima['activity'] = max(maxima['activity'],delta)
                check(delta<=LIMITS['activity'],view+' activity CPU replay tolerance')
            report[sid] = source[sid]
        by_view[view] = dict(n=len(ids),sources=report)
    return dict(views=by_view,max_abs={k:float(v) for k,v in sorted(maxima.items())})


def decode(row,view):
    import av
    if view == 'clean':
        path = Path(row['path'])
        check(sha(path) == row['expected_sha256'], 'original bytes')
    else:
        stem = DATA / 'render32/clips' / digest(row['sample_id'].encode())
        path = stem.with_suffix('.mp4')
        ref = read(stem.with_suffix('.json'))
        check(ref['sample_id'] == row['sample_id'] and ref['original'] == row['expected_sha256'] and
              ref['pts'] == row['native_pts'] and row['render']['crf'] == 32 and
              row['render']['rendered_sha256'] == ref['sha256'] == sha(path), 'CRF32 bytes')
    frames = []
    wanted = dict(zip(row['ordinals'], row['native_pts'], strict=True))
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        stream.thread_count = 1
        for j, frame in enumerate(clip.decode(stream)):
            if j in wanted:
                check(str(frame.pts * frame.time_base) == wanted[j], 'native PTS')
                x = frame.to_ndarray(format='rgb24')
                if view == 'clean':
                    check(digest(x.tobytes()) == row['rgb_sha256'][len(frames)], 'native RGB bytes')
                frames.append(torch.from_numpy(x))
                if len(frames) == 8:
                    break
    check(len(frames) == len(wanted) == 8, 'frame count')
    pixels = torch.stack(frames).permute(0,3,1,2).float().div_(255)
    rgb = torch.nn.functional.interpolate(pixels, size=(224,224), mode='bilinear',
                                          align_corners=False, antialias=True)
    return rgb.contiguous().numpy()


def run():
    check(os.environ.get('CUDA_VISIBLE_DEVICES','')=='','CPU only')
    torch.set_num_threads(1)
    free(DEST,1<<20)
    rev = snapshot()
    stamp,features = validate_stamp()
    check(sha(DATA/'cohort.jsonl')==COHORT and
          read(DATA/'survey/admission.ready.json')['cohort_sha256']==COHORT,'cohort release')
    clean,_ = audit.load_cache('clean',stamp['caches']['clean'])
    other,_ = audit.load_cache('crf32',stamp['caches']['crf32'])
    import json
    with (DATA/'cohort.jsonl').open() as f:
        native = {r['sample_id']:r for r in map(json.loads,f)}
    for data in (clean,other):
        for sid,r in data.items():
            ref = native[sid]
            check(all(ref[k]==r[k] for k in ('expected_sha256','ancestor_id','native_pts','split','label')),
                  'native cohort binding')
            r.update({k:ref[k] for k in ('path','ordinals','rgb_sha256')})
    sources,bins,train,cal,dev = audit.populations(clean,other)
    selected = sample_ids(clean,other,sources)
    cfg = read(audit.DOC/'polarity.json')
    checks = {}
    for view,rows in (('clean',clean),('crf32',other)):
        checks[view] = validate_shards(rows,view,stamp,features['views'][view])
    replay = replay_samples(selected,clean,other,sources,cfg)
    check(snapshot()==rev,'source changed during check')
    free(DEST,1<<20)
    pin(DEST/'check.json',dict(verified=True,commit=rev['commit'],
        archive_sha256=rev['archive_sha256'],source_sha256=sha(DEST/'source.json'),
        features_sha256=sha(DEST/'features.json'),protocol_sha256=sha(audit.DOC/'POLARITY.md'),
        settings_sha256=sha(audit.DOC/'polarity.json'),parent=cfg['parent'],pair=cfg['pair'],
        populations=dict(clean=len(clean),crf32=len(other),train=len(train),calibration=len(cal),dev=len(dev)),
        shards=checks,replay=replay,tolerances=LIMITS,selected=selected,
        note='All shard identities/algebra checked; NumPy feature replay is a deterministic source-stratified sample.'))
    print('verified',sha(DEST/'check.json'))


if __name__=='__main__':
    run()
