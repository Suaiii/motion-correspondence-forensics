"""One frozen D endpoint per public gpu-exec. No training or other inference."""
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from ar6_replay import require_lock, validate_t0
from ar7_core import (A, B4, CELLS, CFG, CONDITIONS, DOSE, LAYERS, R6, RECORD, REFERENCE, RUN,
                      SHARED, archive, check, check_run, free, indices, label, negative, read,
                      report, save, sealed, sha, view_index)


def run(cell):
    start = perf_counter()
    require_lock()
    check_run()
    admission = read(RUN / 'inputs.json')
    check(admission['commit'] == RUN.name and admission['status'] == 'pass', 'admitted inputs')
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
    from ar7_trace import PrefixDetector, compact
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
    with np.load(weights.with_name('scores.npz'),allow_pickle=False) as archive_ids:
        rows = np.r_[archive_ids['cal_indices'],archive_ids['dev_indices']]
    indices(rows,np.concatenate(ids),tag)
    old = archive(cell,'D',splits)
    check(data['residual'].dtype == torch.float32 and len(rows) == 3379 and data['residual'].shape[1:]==(8,7,14,14), 'B4 FP32 inputs')
    with patch('train_temporal.Detector',PrefixDetector):
        model = new_model(cfg, recipe, data, seed, arm)
    check(isinstance(model,PrefixDetector) and model.integrate and model.discrete == (arm == 'i1d1') and
          model.readout == 'ema' and len(model.blocks) == 8 and digest_state(model) == ref['initial_sha256'],
          'original scoring model')
    check(all(torch.isfinite(t).all() for t in state['model'].values()), 'finite checkpoint')
    model.load_state_dict(state['model'], strict=True)
    model.eval().requires_grad_(False)
    before = digest_state(model)
    check(before==R6['models'][tag]['state_sha256'] and model.channel_width==CFG['channels_per_group']
          and not model.dense_reference and not model.bypass_transform, 'B4 D model structure and state')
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
    micro = A['microbatch']
    block = micro*CFG['chunk_batches']
    check(micro == 8, 'original microbatch')
    io = 0.
    checks, files = {}, []
    start_trace = perf_counter()
    for part, part_ids, ref_score, offset in zip(('cal','dev'),ids,scores,(0,len(ids[0])),strict=True):
        for left in range(0,len(part_ids),block):
            right = min(left + block,len(part_ids))
            rows_part = part_ids[left:right]
            path = root / f'{part}-{left:04d}.npz'
            pieces = []
            for j in range(left,right,micro):
                batch_ids = part_ids[j:j+micro]
                select = slice(offset+j, offset+j+len(batch_ids))
                indices(rows[select],batch_ids,'score row join')
                batch = x[torch.from_numpy(batch_ids)].cuda()
                original = torch.as_tensor(ref_score[j:j+micro],device=batch.device)
                pieces.append(compact(model,p08_learning.predict,arm,batch,original,replay['replay'],pilot=(j==0)))
                if j == 0:
                    checks[part] = dict(naive_all_prefixes=True,unchanged_steps=True,splice_equivalent=True,
                                        native_input=True,batch=len(batch),row_negatives=negative(part_ids))
            write_start = perf_counter()
            result = {k:np.concatenate([z[k] for z in pieces]) for k in pieces[0]}
            check(all(np.isfinite(v).all() for v in result.values()), 'nonfinite forward diagnostic')
            check(np.array_equal(result['logits'][:,0],ref_score[left:right]), 'chunk T0')
            check(result['logits'].shape==(len(rows_part),4) and result['gates'].shape==(len(rows_part),4,8,3)
                  and result['mad'].shape==(len(rows_part),3,8,len(LAYERS)) and
                  result['dose'].shape==(len(rows_part),4,8,len(DOSE)), 'diagnostic shape')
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
           archive_sha256=ref['scores_sha256'],inputs_sha256=sha(RUN/'inputs.json'),
           state_sha256=before,unchanged=True,bn_buffers=len(bn),t0=replay,checks=checks,
           conditions=CONDITIONS,layers=LAYERS,dose=DOSE,files=files,clips=len(rows),micro=micro,
           source_seconds=source_seconds,t0_seconds=t0_seconds,trace_seconds=elapsed,write_seconds=io,
           condition_clips_per_second=len(rows)*len(CONDITIONS)/elapsed,peak_bytes=torch.cuda.max_memory_allocated(),
           free_bytes=free(),seconds=perf_counter()-start,torch=str(torch.__version__),gpu=torch.cuda.get_device_name()))


if __name__ == '__main__':
    with torch.inference_mode():
        run((int(sys.argv[1]),sys.argv[2],sys.argv[3]))
