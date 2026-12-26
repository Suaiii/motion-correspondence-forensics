"""Frozen, ID-paired channel interventions. No fitting and no writes to upstream artifacts."""
from collections import Counter
from pathlib import Path
import os
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'event_a'))
from common import (CFG, DOC, GPU_LOCK, REPO, ROOT, TRAIN, atomic, canonical, check, digest, free,
                    lock_new, model_dir, pin, read, sha, snapshot)

RECORD = REPO/'research/records/2026-12-26-snn-channel-swap'
SPEC = read(RECORD/'run.json')
OUT = ROOT.parent/SPEC['run']
CELLS = [(s,a) for s in SPEC['seeds'] for a in SPEC['arms']]


def version():
    v = snapshot()
    check(ROOT.name == SPEC['upstream'] and OUT.name == 'snn_swap_20261226_v2' and
          sha(DOC.parent/'PLAN.md') == v['plan_sha256'] and
          sha(DOC.parent/'run.json') == v['contract_sha256'], 'parent release')
    for path, seal in SPEC['parents'].items():
        check(sha(ROOT/path) == seal, 'changed upstream: '+path)
    return dict(commit=v['commit'], archive=v['archive_sha256'], config=sha(RECORD/'run.json'),
                plan=sha(RECORD/'PLAN.md'), parents=SPEC['parents'], run=SPEC['run'])


def materialize():
    import numpy as np
    from cache import Cache, id_hash
    from material import DATA, load_material, name
    from paired import subsets, REAL, HELD
    rows, _ = load_material()
    sets = subsets(rows)
    full = read(ROOT/'control/full/receipt.json')
    prior = read(ROOT/'control/input_path/receipt.json')
    x = Cache('clean')
    y = Cache('crf32', clean=x)
    scale = [Cache(v,clean=x,tensors=False) for v in ('scale320','scale480')]
    for obj in [x,y,*scale]:
        expected = sets['calibration']+sets['clean'] if obj is x else sets[obj.view]
        check(obj.ids==expected and obj.summary==read(TRAIN/f'a-{obj.view}.json') and
              full['views'][obj.view]==obj.seal['sha256'], 'cache identity '+obj.view)
    ids = sorted(set(scale[0].ids).intersection(y.ids))
    check(ids == sorted(set(scale[1].ids).intersection(y.ids)) and len(ids)==SPEC['n'], 'panel')
    counts = Counter(name(rows[i]) for i in ids)
    check(counts==prior['counts'] and sum(counts[g] for g in HELD)==SPEC['held_n'], 'composition')
    edge = np.quantile([r['mean_motion'] for r in rows.values() if r['split']=='train' and
                        name(r)==REAL], .1)
    check(edge==SPEC['motion_lte']==read(ROOT/'control/motionfull/receipt.json')['edges'][0], 'motion edge')
    render = DATA/'render32'
    release = read(render/'all.json')
    check(release['verified'] and release['completed']==len(y.ids), 'render release')
    cmd = digest(' '.join(release['args']).encode())
    keys = ('sample_id','ancestor_id','expected_sha256','native_pts','generator','label','real_source','split')
    for i in ids:
        a, b = rows[i], y.rows[y.index[i]]
        check(a['split']=='development_test' and all(a[k]==b[k] for k in keys), 'paired identity')
        path = render/'clips'/digest(i.encode())
        marker = read(path.with_suffix('.json'))
        check(marker['sample_id']==i and marker['original']==a['expected_sha256'] and
              marker['pts']==a['native_pts']==b['render']['rendered_pts'] and
              marker['command_sha256']==cmd and
              marker['sha256']==b['render']['rendered_sha256']==sha(path.with_suffix('.mp4')), 'media')
    identity = dict(panel=id_hash(ids), binding=digest(canonical([[rows[i][k] for k in keys] for i in ids])),
                    counts=counts, caches=full['views'], motion_lte=float(edge), render_count=len(ids),
                    n_low=int(sum(name(rows[i])==REAL and rows[i]['mean_motion']<=edge for i in ids)))
    return x,y,ids,identity


def inputs(x, y, ids, key):
    import torch
    check(key in SPEC['order'] and len(ids)==len(set(ids)), 'swap key or duplicate')
    def gather(data):
        return data.x[[data.index[i] for i in ids]]
    if key in ('00','11'):
        return gather(x if key=='00' else y)
    a,b = (y,x) if key=='10' else (x,y)
    p = SPEC['pixel_channels']
    return torch.cat((gather(a)[:,:,:p],gather(b)[:,:,p:]),dim=2)


def replay(net, device, x, y, ids, key, *, compact=False):
    """Keep the parent's batches for 00/11; only overwrite target rows in a clean batch for hybrids."""
    import torch
    layout = y if key=='11' else x
    ref = {i:j for j,i in enumerate(ids)}
    micro = SPEC['micro']
    batches = ([ids[k:k+micro] for k in range(0,len(ids),micro)] if compact else
               [layout.ids[k:k+micro] for k in range(0,len(layout.ids),micro)])
    scores, order = [], []
    with torch.inference_mode():
        for group in batches:
            hit = [j for j,i in enumerate(group) if i in ref]
            if not hit:
                continue
            if len(scores)%128==0:
                free(OUT)
            chosen = [group[j] for j in hit]
            if compact:
                # Reconstruct via slice assignment rather than concatenation, unrelated neighbours.
                batch = x.x[[x.index[i] for i in group]]
                alt = y.x[[y.index[i] for i in group]]
                part = slice(0,5) if key=='10' else slice(5,7)
                batch[:,:,part] = alt[:,:,part]
            else:
                batch = layout.x[[layout.index[i] for i in group]]
                if key in ('10','01'):
                    batch[hit] = inputs(x,y,chosen,key)
            scores.append(net(batch.to(device)).cpu()[hit])
            order.extend(ref[i] for i in chosen)
    check(sorted(order)==list(range(len(ids))), 'coverage')
    result = torch.empty(len(ids),dtype=torch.float32)
    result[order] = torch.cat(scores)
    check(torch.isfinite(result).all().item(),'nonfinite score')
    return result.numpy()


def compare(actual, expected, threshold):
    import numpy as np
    diff = np.abs(actual.astype(float)-expected.astype(float))
    flips = int(((actual>threshold)!=(expected>threshold)).sum())
    check(actual.shape==expected.shape and diff.max()<SPEC['max_abs_exclusive'] and
          flips<=SPEC['max_flips'], ('replay failed',diff.max(),flips))
    return dict(max_abs=float(diff.max()),flips=flips,n=len(diff),nonzero=int((diff>0).sum()))


def load(seed, arm, x, y, ids, device):
    import numpy as np
    from cache import verify_output
    from engine import load_checkpoint, make_identity, model_hash, plan, terminal_check
    from event_model import build
    folder = model_dir(seed,arm)
    code = read(TRAIN/'a-version.json')
    _, order = plan(x,seed)
    check(code['commit']==SPEC['model_commit'] and order==read(folder.parent/'a-pairing.json')['epoch_order'],
          'upstream model or visits')
    net = build(seed,arm)
    identity = make_identity(code,seed,arm,x,net,order)
    check(identity==read(folder/'identity.json'),'model identity')
    term = terminal_check(folder,identity,deep=True)
    load_checkpoint(folder,identity,net,device)
    check(model_hash(net)==term['state_sha256'],'weight identity')
    scores, hashes = {}, {}
    for key, data in [('00',x),('11',y)]:
        hashes[key] = verify_output(folder,data,identity,term)['sha256']
        with np.load(folder/(data.view+'.npz'),allow_pickle=False) as z:
            index = {i:j for j,i in enumerate(z['sample_id'].tolist())}
            values = z['logit']
            scores[key] = values[[index[i] for i in ids]]
            if key=='00':
                cal = values[:SPEC['calibration']['n']].astype(float)
                check(all(x.rows[x.index[i]]['split']=='calibration' for i in x.ids[:len(cal)]), 'calibration')
    threshold = float(np.sort(cal)[-SPEC['calibration']['rank_desc']])
    check(np.isfinite(cal).all() and cal.std()>0, 'scale')
    meta = dict(seed=seed,arm=arm,checkpoint=term['sha256'],state=term['state_sha256'],
                original=hashes,threshold=threshold,sd=float(cal.std()))
    return net.to(device).eval().requires_grad_(False),scores,meta


def save(path, values):
    import numpy as np
    if not path.is_file():
        atomic(path,lambda f:np.savez(f,**values))
    with np.load(path,allow_pickle=False) as z:
        check(set(z.files)==set(values) and all(np.array_equal(z[k],v) for k,v in values.items()),'readback')
    return sha(path)


def main():
    import numpy as np
    from worker import acquire, query
    t0 = time.monotonic()
    v = version()
    check(SPEC['micro']==CFG['micro']==8 and CFG['min_free_gib']==SPEC['min_free_gib']==15 and
          not SPEC['train'] and not SPEC['refit'] and len(CELLS)==9, 'settings')
    free(ROOT,128<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'run.lock'):
        pin(OUT/'version.json',v)
        check(not (OUT/'receipt.json').exists(),'already complete')
        dest = OUT/'predictions'
        dest.mkdir(exist_ok=True)
        uuid = query('gpu','uuid')[0]
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid,CUBLAS_WORKSPACE_CONFIG=':4096:8')
        import torch
        from engine import configure, model_hash
        configure()
        x,y,ids,panel = materialize()
        pin(OUT/'panel.json',panel)
        print('verified material',panel['counts'],panel['n_low'],flush=True)
        check(not torch.cuda.is_initialized(),'early CUDA')
        guard,wait = acquire(uuid,'channel swap',OUT)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        check(torch.cuda.device_count()==1,'single GPU')
        start = time.monotonic()
        endpoints, checked, bases = {}, {}, {}
        for phase in ('replay','mix'):
            if phase=='mix':
                check(len(bases)==9 and read(OUT/'baseline.json')==checked,'all replays required')
            for seed,arm in CELLS:
                free(OUT,8<<20)
                check(os.path.samestat(os.fstat(guard),GPU_LOCK.stat()), 'lock changed')
                net,ref,meta = load(seed,arm,x,y,ids,device)
                key = f'{seed}-{arm}'
                if phase=='replay':
                    bases[key] = {k:replay(net,device,x,y,ids,k) for k in ('00','11')}
                    tests = {k:compare(z,ref[k],meta['threshold']) for k,z in bases[key].items()}
                    checked[key] = dict(model=meta,checks=tests)
                else:
                    check(meta==checked[key]['model'],'model changed between stages')
                    mixed = {k:replay(net,device,x,y,ids,k) for k in ('10','01')}
                    tests = {k:compare(z,replay(net,device,x,y,ids[::-1],k,compact=True)[::-1],
                                       meta['threshold']) for k,z in mixed.items()}
                    out = dest/(key+'.npz')
                    values = dict(sample_id=np.array(ids),
                                  ancestor_id=np.array([x.rows[x.index[i]]['ancestor_id'] for i in ids]),
                                  **bases[key],**mixed)
                    endpoints[key] = dict(**checked[key],mixed_checks=tests,sha256=save(out,values))
                check(model_hash(net)==meta['state'] and not any(m.training for m in net.modules()),'mutation')
                del net
                x.unchanged()
                y.unchanged()
                print(phase,key,tests,round(time.monotonic()-start,1),flush=True)
            if phase=='replay':
                pin(OUT/'baseline.json',checked)
        check(len(endpoints)==9 and version()==v, 'matrix')
        pin(OUT/'receipt.json',dict(**v,verified=True,endpoints=endpoints,panel=panel,
            baseline=sha(OUT/'baseline.json'),training=False,refit=False,wait_seconds=wait,
            elapsed_seconds=time.monotonic()-t0,gpu_lock_seconds=time.monotonic()-start,
            peak_bytes=torch.cuda.max_memory_allocated(),free_bytes=free(OUT)))
        print('complete',sha(OUT/'receipt.json'),flush=True)


if __name__=='__main__':
    main()
