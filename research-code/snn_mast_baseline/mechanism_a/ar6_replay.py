"""One frozen D endpoint per public gpu-exec. No training or other inference."""
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from ar6_core import (B4, CELLS, CFG, CONDITIONS, PAIRS, R5, RECORD, REFERENCE, RUN, SHARED,
                      archive, check, check_run, cuts, free, indices, label, negative, positions,
                      read, report, save, sealed, sha, view_index)


def require_lock():
    lock = Path('runs/r016_training_20261201/gpu.lock').resolve()
    inherited = any(f.resolve() == lock for f in Path('/proc/self/fd').iterdir())
    check(inherited and os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'), 'use public gpu-exec')


def validate_t0(actual, old):
    check(len(actual) == len(old) == 2 and all(a.shape == b.shape for a,b in zip(actual,old)), 'T0 shapes')
    ref, replay = cuts(old[0]), cuts(actual[0])
    result = dict(archived=ref, replay=replay)
    for name, got, target in zip(('cal','dev'),actual,old,strict=True):
        err = float(np.abs(got-target).max())
        flips = [int(((got>t) != (target>t)).sum()) for t in ref]
        own = [int(((got>u) != (target>t)).sum()) for t,u in zip(ref,replay)]
        check(err <= CFG['t0_tolerance'] and flips == own == [0,0], f'T0 mismatch {name} {err} {flips} {own}')
        result[name] = dict(n=len(got), max_abs=err, flips=flips, replay_cut_flips=own)
    return result


def controls(model, predict, arm, batch, reference, fields):
    """Compare original, identity gather, true no-integration, and inverse permutation."""
    def run(mode, field=None, base=None):
        return model.capture(predict,arm,batch,mode,field=field,t0=base)
    orig = run('T0')
    check(torch.equal(orig['logit'], reference), 'pilot T0')
    same = torch.arange(196, device=batch.device).expand(len(batch),6,-1)
    identity = run('identity',same)
    check(all(torch.equal(z,identity[k]) for k,z in orig.items()), 'identity path')
    reset = run('T2')
    inverse = run('reset_restore')
    check(all(torch.equal(z,inverse[k]) for k,z in reset.items()) and not reset['history'].any()
          and torch.equal(reset['x'],reset['v']), 'T2 reset and inversion')
    model.integrate = False
    try:
        no_history = predict(arm,model,batch)[0]
    finally:
        model.integrate = True
    check(torch.equal(no_history,reset['logit']), 'native no-integration vs T2')
    from ar6_trace import P, INV, reorder
    order = run('T1')
    restore = run('T1_restore')
    check(torch.equal(order['x'],reorder(orig['x'],P)) and
          torch.equal(restore['activation'],reorder(order['activation'],INV)) and
          torch.equal(restore['x'],orig['x']), 'P and inverse')
    head = run('T1_head',base=orig)
    check(torch.equal(head['gate_stats'],orig['gate_stats']) and
          torch.equal(head['head_stats'],reorder(orig['gate_stats'],P)), 'head-only permutation')
    delayed = run('T3')
    check(torch.equal(delayed['history'][:,2:],delayed['u'][:,:-2]) and
          torch.equal(delayed['v'][:,:2],orig['v'][:,:2]), 'delay')
    for name,field in zip(('aligned','sham'),fields,strict=True):
        trace = run(name,field)
        previous = trace['u'][:,1:-1].flatten(-2)
        expected = previous.gather(-1,field[:,:,None,None,:].expand_as(previous))
        check(torch.equal(trace['history'][:,2:].flatten(-2),expected) and
              torch.equal(trace['v'][:,:2],orig['v'][:,:2]), name+' read location')
    return dict(identity=True, native_reset=True, inverse=True, restore=True, head_only=True,
                delay=True, spatial=True, batch=len(batch))


def run(cell):
    start = perf_counter()
    require_lock()
    check_run()
    admission = read(RUN / 'admission0.json')
    check(admission['commit'] == RUN.name and admission['status'] == 'pass', '0A gate')
    check(cell in CELLS, 'unregistered model')
    seed, direction, arm = cell
    if seed != 101:
        gate = read(RUN / 'admission101.json')
        check(gate['commit'] == RUN.name and gate['status'] == 'pass' and len(gate['receipts']) == 4,'101 gate')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    check(torch.__version__ == CFG['engine'] and torch.cuda.device_count() == 1, 'runtime')
    torch.cuda.reset_peak_memory_stats()
    frozen_source = (B4 / 'frozen-trainer').resolve()
    sys.path[:0] = [str(frozen_source), str((B4 / 'research-code/snn_mast_baseline/optimization_b').resolve())]
    import model as backbone
    import p08_learning
    from b3_train import new_model, digest_state
    from ar6_trace import TraceDetector, STEPS, END, compact
    check(all(Path(m.__file__).resolve() == frozen_source / (m.__name__+'.py') for m in (backbone,p08_learning)),
          'frozen import path')
    cfg = sealed(B4 / RECORD / 'optimization-b/B4_CONFIG.json',SHARED['b4_config_sha256'])
    recipe = sealed(frozen_source / 'OVERNIGHT_TRAIN_CONFIG_20261213.json',cfg['train_config_sha256'])
    tag = label(cell)
    root = RUN / 'models' / tag
    root.mkdir(parents=True,exist_ok=True)
    check(not (root / 'complete.json').exists(), 'already complete')
    ref = REFERENCE['endpoints'][tag+'-D']
    weights = B4 / 'models' / (tag+'-D') / 'latest.pt'
    sha(weights,ref['checkpoint_sha256'])
    state = torch.load(weights,map_location='cpu',weights_only=True,mmap=True)
    cache = Path(SHARED['dense'])
    sha(cache,SHARED['dense_sha256'])
    data = torch.load(cache,map_location='cpu',weights_only=True,mmap=True)
    _, splits = view_index()
    ids = (splits['calibration'],splits['development_test'])
    joined = np.concatenate(ids)
    rows, aligned, sham, _ = positions('evaluation',joined)
    old = archive(cell,'D',splits)
    check(data['residual'].dtype == torch.float32 and len(rows) == 3379, 'B4 FP32 inputs')
    with patch('train_temporal.Detector',TraceDetector):
        model = new_model(cfg, recipe, data, seed, arm)
    check(isinstance(model,TraceDetector) and model.integrate and model.discrete == (arm == 'i1d1') and
          model.readout == 'ema' and len(model.blocks) == 8 and digest_state(model) == ref['initial_sha256'],
          'original scoring model')
    model.load_state_dict(state['model'], strict=True)
    model.eval().requires_grad_(False)
    before = digest_state(model)
    bn = {k:v.clone() for k,v in model.named_buffers()}
    check(all(p.dtype == torch.float32 for p in model.parameters()) and bn, 'FP32 and BN')
    x = data['residual']
    source_seconds = perf_counter()-start
    began = perf_counter()
    scores = tuple(p08_learning.score(arm,model,x,torch.as_tensor(part))[0].numpy() for part in ids)
    replay = validate_t0(scores,old)
    t0_seconds = perf_counter()-began
    report(root / 't0.json', replay)
    print(tag,'T0 verified',replay['cal']['max_abs'],replay['dev']['max_abs'],flush=True)
    micro = CFG['microbatch']
    block = micro*CFG['chunk_batches']
    check(micro == 8, 'original microbatch')
    io = 0.
    checks, files = {}, []
    start_trace = perf_counter()
    zero_count = int((aligned == np.arange(196)).all((1,2)).sum())
    check(zero_count > 0, 'zero-movement cases')
    for part, part_ids, ref_score, offset in zip(('cal','dev'),ids,scores,(0,len(ids[0])),strict=True):
        for left in range(0,len(part_ids),block):
            right = min(left + block,len(part_ids))
            rows_part = part_ids[left:right]
            path = root / f'{part}-{left:04d}.npz'
            pieces = []
            for j in range(left,right,micro):
                batch_ids = part_ids[j:j+micro]
                select = slice(offset+j, offset+j+len(batch_ids))
                indices(rows[select],batch_ids,'position lookup')
                batch = x[torch.from_numpy(batch_ids)].cuda()
                fields = [torch.as_tensor(f[select],dtype=torch.long,device=batch.device) for f in (aligned,sham)]
                original = torch.as_tensor(ref_score[j:j+micro],device=batch.device)
                if j == 0:
                    checks[part] = controls(model,p08_learning.predict,arm,batch,original,fields)
                    checks[part]['row_negatives'] = negative(part_ids)
                pieces.append(compact(model,p08_learning.predict,arm,batch,*fields,original))
            write_start = perf_counter()
            result = {k:np.concatenate([z[k] for z in pieces]) for k in pieces[0]}
            check(all(np.isfinite(v).all() for v in result.values()), 'nonfinite forward diagnostic')
            check(np.array_equal(result['logits'][:,0],ref_score[left:right]), 'chunk T0')
            save(path,rows=rows_part,**result)
            files.append(dict(name=path.name,split=part,n=len(rows_part),sha256=sha(path)))
            io += perf_counter()-write_start
            if right == len(part_ids) or len(files)%5 == 0:
                print(tag,part,right,'of',len(part_ids),'sec',round(perf_counter()-start,2),flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start_trace
    check(digest_state(model) == before and all(torch.equal(bn[k],v) for k,v in model.named_buffers()) and
          all(not module.training for module in model.modules()), 'model state changed')
    report(root/'complete.json', dict(status='pass',commit=RUN.name,tag=tag,checkpoint_sha256=ref['checkpoint_sha256'],
           archive_sha256=ref['scores_sha256'],field_sha256=R5['fields']['evaluation']['field_sha256'],
           state_sha256=before,unchanged=True,bn_buffers=len(bn),t0=replay,checks=checks,zero_verified=zero_count,
           conditions=CONDITIONS,steps=STEPS,end=END,pairs=PAIRS,files=files,clips=len(rows),micro=micro,
           source_seconds=source_seconds,t0_seconds=t0_seconds,trace_seconds=elapsed,write_seconds=io,
           condition_clips_per_second=len(rows)*len(CONDITIONS)/elapsed,peak_bytes=torch.cuda.max_memory_allocated(),
           free_bytes=free(),seconds=perf_counter()-start,torch=str(torch.__version__),gpu=torch.cuda.get_device_name()))


if __name__ == '__main__':
    with torch.inference_mode():
        run((int(sys.argv[1]),sys.argv[2],sys.argv[3]))
