"""Replay the three event groups on the verified 1,207-video panel. No fitting."""
import os
import time

import numpy as np

import swap
from common import CFG, GPU_LOCK, REPO, ROOT, check, free, lock_new, log, pin, read, sha


RECORD = REPO / 'research/records/2026-12-26-snn-event-split'
SPEC = read(RECORD/'run.json')
OUT = ROOT.parent/SPEC['run']
ORDER = ['000','100','010','110','001','101','011','111']
REUSE = {'000':'00', '110':'10', '001':'01', '111':'11'}
NEW = ('100','010','101','011')


def version():
    v = swap.version()
    check(OUT==ROOT.parent/'snn_event_split_20261226_v1' and SPEC['swap']==swap.OUT.name and
          SPEC['order']==ORDER and len(swap.CELLS)==9 and SPEC['type']=='exposed_development' and
          not SPEC['train_snn'] and not SPEC['refit_snn'] and
          SPEC['groups']=={'structure':[0,1,2],'difference':[3,4],'trajectory':[5,6]}, 'event split identity')
    for k in ('upstream','arms','seeds','n','held_n','motion_lte','calibration','micro',
              'max_abs_exclusive','max_flips','min_free_gib'):
        check(SPEC[k]==swap.SPEC[k], 'upstream contract '+k)
    check(SPEC['micro']==CFG['micro']==8 and SPEC['min_free_gib']==CFG['min_free_gib']==15,
          'resource contract')
    audit = read(swap.OUT/'verification.json')
    check(sha(swap.OUT/'verification.json')==SPEC['swap_verification'] and audit['verified'] and
          all(audit[k]==v[k] for k in ('run','config','plan','parents')), 'parent verification')
    check(audit['files']['receipt']==SPEC['swap_receipt'] and
          sha(swap.OUT/'overlap.json')==SPEC['swap_overlap'] and
          all(sha(swap.OUT/(k+'.json'))==h for k,h in audit['files'].items()), 'parent seals')
    return dict(commit=v['commit'], archive=v['archive'], run=SPEC['run'],
                config=sha(RECORD/'run.json'), plan=sha(RECORD/'PLAN.md'),
                protocol=sha(RECORD/'a/PROTOCOL.md'), swap=swap.OUT.name,
                swap_verification=SPEC['swap_verification'], swap_receipt=SPEC['swap_receipt'],
                swap_overlap=SPEC['swap_overlap'])


def parent_values(key, sample_id, ancestor_id, record):
    """Anchor old scores by signatures AND exact row identities, before any new forward pass."""
    path = swap.OUT/'predictions'/(key+'.npz')
    check(sha(path)==record['sha256'], 'parent score digest '+key)
    with np.load(path,allow_pickle=False) as z:
        check(sorted(z.files)==sorted(['sample_id','ancestor_id',*REUSE.values()]) and
              np.array_equal(sample_id,z['sample_id']) and np.array_equal(ancestor_id,z['ancestor_id']),
              'parent row order '+key)
        values = {k:z[old] for k,old in REUSE.items()}
    check(all(v.shape==sample_id.shape and v.dtype==np.float32 and np.isfinite(v).all()
              for v in values.values()), 'parent scores '+key)
    return values


def replay(net, device, x, y, ids, key, *, reverse=False):
    """Two independent layouts and constructions. Only rows with matched IDs are ever forwarded."""
    import torch
    check(key in ORDER and len(set(ids))==len(ids)>0, 'key or duplicate ID')
    source = {'0':x, '1':y}
    ordered = ids[::-1] if reverse else ids
    parts = []
    micro = SPEC['micro']
    with torch.inference_mode():
        for start in range(0,len(ids),micro):
            batch = ordered[start:start+micro]
            if reverse:
                # Choose each channel from the protocol separately, rather than contiguous slices.
                data = x.x[[x.index[i] for i in batch]]
                alt = y.x[[y.index[i] for i in batch]]
                for bit,group in zip(key,('structure','difference','trajectory')):
                    if bit=='1':
                        channels = SPEC['groups'][group]
                        data[:,:,channels] = alt[:,:,channels]
            else:
                fields = []
                for bit,section in zip(key,(slice(0,3),slice(3,5),slice(5,7))):
                    obj = source[bit]
                    fields.append(obj.x[[obj.index[i] for i in batch],:,section])
                data = torch.cat(fields,dim=2)
            parts.append(net(data.to(device)).cpu())
    values = torch.cat(parts)
    check(values.shape==(len(ids),) and values.dtype==torch.float32 and
          torch.isfinite(values).all().item(),'invalid output '+key)
    return (values.flip(0) if reverse else values).numpy()


def main():
    from worker import acquire, query
    t0 = time.monotonic()
    v = version()
    free(ROOT,128<<20)
    OUT.mkdir(exist_ok=True)
    with lock_new(OUT/'a.lock'):
        pin(OUT/'a_version.json',v)
        check(not (OUT/'a_receipt.json').exists(),'A already complete')
        dest = OUT/'predictions'
        dest.mkdir(exist_ok=True)
        uuid = query('gpu','uuid')[0]
        check(uuid.startswith('GPU-'),'GPU missing')
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid,CUBLAS_WORKSPACE_CONFIG=':4096:8')
        import torch
        from engine import configure, model_hash
        configure()
        x,y,ids,panel = swap.materialize()
        prior = read(swap.OUT/'receipt.json')
        check(prior['verified'] and not prior['training'] and not prior['refit'] and
              panel==prior['panel'] and panel['counts']['kinetics400']==SPEC['real_n'] and
              set(prior['endpoints'])=={f'{s}-{a}' for s,a in swap.CELLS},'verified panel')
        sample_id = np.asarray(ids)
        ancestor_id = np.asarray([x.rows[x.index[i]]['ancestor_id'] for i in ids])
        parent = {k:parent_values(k,sample_id,ancestor_id,r) for k,r in prior['endpoints'].items()}
        progress = OUT/'a_progress.jsonl'
        log(progress,event='panel_verified',n=len(ids),counts=panel['counts'],n_low=panel['n_low'])
        check(not torch.cuda.is_initialized(),'early CUDA')
        guard,wait = acquire(uuid,'three event groups',OUT)
        start = time.monotonic()
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        check(torch.cuda.device_count()==1,'single GPU')
        bases, endpoints = {}, {}
        for phase in ('replay','split'):
            if phase=='split':
                check(len(bases)==9 and read(OUT/'a_baseline.json')==bases,'all nine baselines required')
            for seed,arm in swap.CELLS:
                free(OUT,8<<20)
                check(os.path.samestat(os.fstat(guard),GPU_LOCK.stat()),'GPU lock changed')
                tag = f'{seed}-{arm}'
                net,ref,meta = swap.load(seed,arm,x,y,ids,device)
                check(meta==prior['endpoints'][tag]['model'],'model/threshold identity '+tag)
                cut = meta['threshold']
                if phase=='replay':
                    tests = {}
                    for k in ('000','111'):
                        check(np.array_equal(ref[REUSE[k]],parent[tag][k]),'unmatched official baseline')
                        tests[k] = swap.compare(replay(net,device,x,y,ids,k),parent[tag][k],cut)
                    bases[tag] = dict(model=meta,checks=tests,parent_sha256=prior['endpoints'][tag]['sha256'])
                else:
                    mixed, tests = {}, {}
                    for k in NEW:
                        free(OUT,8<<20)
                        mixed[k] = replay(net,device,x,y,ids,k)
                        again = replay(net,device,x,y,ids,k,reverse=True)
                        tests[k] = swap.compare(mixed[k],again,cut)
                    values = {**parent[tag],**mixed}
                    output = dict(sample_id=sample_id,ancestor_id=ancestor_id,**{k:values[k] for k in ORDER})
                    sealed = swap.save(dest/(tag+'.npz'),output)
                    endpoints[tag] = dict(**bases[tag],mixed_checks=tests,sha256=sealed)
                check(model_hash(net)==meta['state'] and not any(m.training for m in net.modules()),'mutation')
                del net
                x.unchanged()
                y.unchanged()
                log(progress,event=phase,tag=tag,checks=tests,elapsed=time.monotonic()-start)
            if phase=='replay':
                pin(OUT/'a_baseline.json',bases)
        check(len(endpoints)==9 and version()==v and
              all(sha(dest/(k+'.npz'))==r['sha256'] for k,r in endpoints.items()),'matrix')
        pin(OUT/'a_receipt.json',dict(**v,verified=True,endpoints=endpoints,panel=panel,order=ORDER,
            baseline=sha(OUT/'a_baseline.json'),training=False,refit=False,wait_seconds=wait,
            elapsed_seconds=time.monotonic()-t0,gpu_lock_seconds=time.monotonic()-start,
            peak_bytes=torch.cuda.max_memory_allocated(),free_bytes=free(OUT)))
        log(progress,event='complete',sha256=sha(OUT/'a_receipt.json'))


if __name__=='__main__':
    main()
