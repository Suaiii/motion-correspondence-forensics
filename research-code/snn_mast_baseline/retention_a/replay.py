"""One frozen checkpoint, replay admission first. No parameter updates or training."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from contract import (A2,B4,CELLS,CFG,COND,FIELDS,R2,R7,REF,RUN,S,atomic,check,digest,label,old,read,
                      report,same,sealed,sha,sources,space,training,validate_snapshot)
from intervention import dose,exchange,means,replay_check,select,view


def model_digest(model):
    ids = {name:digest(value.detach().cpu().contiguous().numpy().tobytes()) for name,value in model.state_dict().items()}
    return digest(json.dumps(ids,sort_keys=True).encode())


def hook_score(score,arm,net,data,rows,callback):
    handle = net.fusion.register_forward_pre_hook(callback)
    try:
        return score(arm,net,data,rows)[0].numpy()
    finally:
        handle.remove()


@torch.inference_mode()
def run(cell):
    start = perf_counter()
    lock = Path('runs/r016_training_20261201/gpu.lock').resolve()
    check(any(f.resolve()==lock for f in Path('/proc/self/fd').iterdir()) and
          os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'),'public lock required')
    check(cell in CELLS and torch.__version__==CFG['torch'] and torch.cuda.device_count()==1,'registered runtime')
    seed,d,arm = cell
    tag = label(cell)
    root = RUN/'models'/tag
    snapshot = validate_snapshot()
    admission = read(RUN/'inputs.json')
    check(admission['status']=='pass' and admission['snapshot']==snapshot and admission['archived_rate_checks']==288,'admission')
    if seed!=101:
        gate = read(RUN/'admitted101.json')
        check(gate['commit']==RUN.name and len(gate['models'])==4,'101 first')
    check(not (root/'complete.json').exists(),'already complete')
    space()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    base = (B4/'frozen-trainer').resolve()
    sys.path.insert(0,str(base))
    import model,p08_learning,train_temporal
    for m in (model,p08_learning,train_temporal):
        check(Path(m.__file__).resolve()==base/(m.__name__+'.py'),'frozen import')
    cfg = sealed(B4/'research/records/2026-12-04-snn-propagation/optimization-b/B4_CONFIG.json',S['b4_config_sha256'])
    recipe = sealed(base/'OVERNIGHT_TRAIN_CONFIG_20261213.json',cfg['train_config_sha256'])
    ref = REF[tag+'-D']
    weight = B4/'models'/(tag+'-D')/'latest.pt'
    sha(weight,ref['checkpoint_sha256'])
    state = torch.load(weight,weights_only=True,map_location='cpu',mmap=True)
    sha(S['dense'],S['dense_sha256'])
    cache = torch.load(S['dense'],weights_only=True,map_location='cpu',mmap=True)
    torch.manual_seed(seed)
    net = train_temporal.make_scoring_model(arm,cache,recipe['scale'],atan_backward=cfg['backends'][arm]).cuda()
    check(model_digest(net)==ref['initial_sha256'] and net.integrate and net.discrete==(arm=='i1d1') and
          len(net.blocks)==8 and not net.dense_reference and net.readout=='ema' and not net.bypass_transform and
          net.channel_width==20 and isinstance(net.fusion[0],torch.nn.Conv2d),'B4 D structure or initialization')
    net.load_state_dict(state['model'],strict=True)
    net.eval().requires_grad_(False)
    before = model_digest(net)
    buffers = {k:b.clone() for k,b in net.named_buffers()}
    check(before==R7['models'][tag]['state_sha256'] and buffers and
          all(p.dtype==torch.float32 and not p.requires_grad for p in net.parameters()),'state')
    views,parts = sources()
    fit = training(views,parts,d)
    check(digest(fit.astype('<i8').tobytes())==admission['training_ids_sha256'][d],'fit ids')
    x = cache['residual']
    score = p08_learning.score
    setup = perf_counter()-start
    began = perf_counter()
    chunks = []
    def collect(_,args):
        chunks.append(means(args[0]))
    hook_score(score,arm,net,x,torch.from_numpy(fit),collect)
    activity = torch.cat(chunks).cpu().numpy()
    channels,matches = select(activity)
    mask = torch.as_tensor(channels,device='cuda')
    check(len(torch.unique(mask))==14,'distinct channels')
    selection_s = perf_counter()-began
    # Freeze P and C before admitting calibration and dev views for this checkpoint.
    report(root/'selection.json',dict(tag=tag,commit=RUN.name,rows=798,channels=channels.tolist(),pairs=matches))
    began = perf_counter()
    cal,dev = parts['calibration'],parts['development_test']
    sha(A2/'paired.npy',R2['paired_feature_sha256'])
    sha(A2/'models'/(tag+'-D.npz'),admission['models'][tag]['ar2_sha256'])
    pair = np.load(A2/'paired.npy',mmap_mode='c',allow_pickle=False)
    clean,codec = torch.from_numpy(pair[0]),torch.from_numpy(pair[2])
    same(dev,read(A2/'inputs.json')['dev'],'A-R2 sequence')
    archived = old(cell,parts)
    local = torch.arange(len(dev))
    new_cal = score(arm,net,x,torch.from_numpy(cal))[0].numpy()
    raw = score(arm,net,clean,local)[0].numpy()
    u = score(arm,net,codec,local)[0].numpy()
    cuts = np.sort(archived[0])[[-21,-5]].tolist()
    own = np.sort(new_cal)[[-21,-5]].tolist()
    checks = {k:replay_check(z,ref0,cuts,own) for k,z,ref0 in zip(('cal','raw','U'),(new_cal,raw,u),archived,strict=True)}
    empty_ids = mask.flatten()[:0]
    def empty(_,args):
        z = args[0]
        out = exchange(z,empty_ids,view(z)[:,1:,:0])
        check(torch.equal(out,z),'empty changed activation')
        return (out,)
    noop = hook_score(score,arm,net,codec,local,empty)
    check(np.array_equal(noop,u),'empty changed scores')
    checks['empty'] = replay_check(noop,u,cuts,cuts)
    replay_s = perf_counter()-began
    report(root/'admission.json',dict(commit=RUN.name,tag=tag,checks=checks,cutoffs=cuts,replayed=own))
    print(tag,'original, U and empty passed',flush=True)
    # Stream paired microbatches. U, P, C all recompute native dynamics on the same codec input.
    began = perf_counter()
    results,diagnostics = [],[]
    verified = 0
    for batch in local.split(CFG['micro']):
        first,last = batch[0].item(),batch[-1].item()+1
        same(dev[batch.numpy()],dev[first:last],'microbatch rows')
        donor = []
        def capture(_,args):
            donor.append(view(args[0])[:,1:].index_select(2,mask.flatten()))
        repeated = hook_score(score,arm,net,clean,batch,capture)
        check(np.array_equal(repeated,raw[first:last]) and len(donor)==1,'paired donor')
        observed,conditions,values = [],[],[]
        for j in range(2):
            ids = mask[j]
            src = donor[0][:,:,7*j:7*j+7]
            def restore(_,args):
                z = args[0]
                a = view(z)
                if j==0:
                    observed.append(a)
                else:
                    check(torch.equal(observed[0],a),'processing recurrence changed')
                b = exchange(z,ids,src)
                restored = view(b)
                # Separate full-array reference for all steps and all untouched locations.
                reference = a.clone()
                reference[:,1:,ids] = src
                check(torch.equal(restored,reference) and torch.equal(a[:,0],restored[:,0]),'replacement scope')
                values.append(dose(a[:,1:].index_select(2,ids),src))
                return (b,)
            conditions.append(hook_score(score,arm,net,codec,batch,restore))
        check(len(observed)==1 and len(values)==2,'hook count')
        diagnostics.append(torch.stack(values,1).cpu().numpy())
        results.append(np.column_stack((u[first:last],*conditions)))
        verified += len(batch)
    torch.cuda.synchronize()
    replace_s = perf_counter()-began
    logits,diag = np.concatenate(results),np.concatenate(diagnostics)
    check(logits.shape==(2979,3) and diag.shape==(2979,2,7,len(FIELDS)) and verified==2979 and
          np.isfinite(logits).all() and np.isfinite(diag).all() and np.array_equal(logits[:,0],u),'diagnostic coverage')
    check(model_digest(net)==before and all(torch.equal(buffers[k],b) for k,b in net.named_buffers()) and
          all(not mod.training for mod in net.modules()),'frozen state changed')
    dest = root/'paired.npz'
    atomic(dest,lambda f:np.savez(f,dev=dev,cal_ids=cal,train=fit,activity=activity,channels=channels,
                  calibration=archived[0],cal_replay=new_cal,raw=raw,empty=noop,scores=logits,dose=diag),True)
    report(root/'complete.json',dict(commit=RUN.name,tag=tag,status='pass',checkpoint_sha256=ref['checkpoint_sha256'],
           state_sha256=before,inputs_sha256=sha(RUN/'inputs.json'),sha256=sha(dest),selection_sha256=sha(root/'selection.json'),
           admission_sha256=sha(root/'admission.json'),unchanged=True,buffers=len(buffers),conditions=COND,fields=FIELDS,
           micro=CFG['micro'],checks=checks,cuts=cuts,own=own,verified=verified,setup_s=setup,select_s=selection_s,
           replay_s=replay_s,replace_s=replace_s,seconds=perf_counter()-start,paired_clips_s=verified/(replay_s+replace_s),
           forward_clips=798+400+6*verified,peak_bytes=torch.cuda.max_memory_allocated(),
           peak_reserved=torch.cuda.max_memory_reserved(),free_end=space(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__)))
    print(tag,'paired',verified,'elapsed',round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    run((int(sys.argv[1]),sys.argv[2],sys.argv[3]))
