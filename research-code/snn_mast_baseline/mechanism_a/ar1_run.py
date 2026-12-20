"""Resumable feature production and one-endpoint frozen replay for A-R1."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from ar1_panel import ARMS, VIEWS, array_sha, load_panel, model_reference, subset
from core import HELPER, PROJECT, ROOT, ROLES, SUMMARY, atomic, read, report, require, sha

RUN = ROOT / 'mech_a' / os.environ.get('AR1_RUN_ID', 'ar1_codec_pair_v1')
RECOVERY_RUN = 'ar1_codec_pair_v4'
CODE = Path(__file__).resolve().parent
RECORD = CODE.parents[2] / 'research/records/2026-12-04-snn-propagation/mechanism-a'


def task_plan(config):
    data, lookup, panels, pilot = load_panel(config)
    groups = panels['993']['groups']
    all_ids = sorted(groups)
    return data, lookup, groups, pilot, all_ids


def selected(stage, groups, pilot, all_ids):
    if stage == 'pilot':
        return pilot
    others = [a for a in all_ids if a not in set(pilot)]
    if stage == 'recovery':
        receipt = read(RUN/'reuse.json')
        expected = others[receipt['rgb']['groups'] - len(pilot)]
        require(min(groups[expected].values()) == receipt['next_group_min_index'] == 3303,
                'Unexpected first recovery ancestor')
        return [expected]
    return others


def processes(args, config):
    started = perf_counter()
    RUN.mkdir(exist_ok=True)
    work = RUN / 'rgb'
    work.mkdir(exist_ok=True)
    data, lookup, groups, pilot, all_ids = task_plan(config)
    chosen = selected(args.stage, groups, pilot, all_ids)
    if args.stage != 'pilot':
        gate = read(RUN/'pilot.json')
        require(gate['pass'] and gate['config_sha256'] == sha(args.config), 'No engineering admission')
    timing = RUN/f'native-{args.stage}.json'
    if RUN.name == RECOVERY_RUN and timing.exists():
        return
    from ar1_media import prepare_video
    torch.set_num_threads(1)
    temp = RUN / 'scratch'
    temp.mkdir(exist_ok=True)
    version = subprocess.check_output(['ffmpeg','-version'], text=True).splitlines()[:3]
    with ThreadPoolExecutor(max_workers=config['cpu_workers']) as pool:
        for ancestor in chosen:
            indices = sorted(groups[ancestor].values())
            name = str(indices[0])
            out, seal = work/f'{name}.npz', work/f'{name}.json'
            if seal.exists():
                verify_shard(seal, out, args.config)
                continue
            require(shutil.disk_usage(RUN).free >= config['minimum_free_bytes'], 'Disk floor reached. Stop and report.')
            batch = [lookup[data['rows'][i]['sample_id']] for i in indices]
            encode_timeout = 1200 if RUN.name == RECOVERY_RUN else 240
            results = list(pool.map(lambda row: prepare_video(
                row, temp, config['codec'], encode_timeout=encode_timeout), batch))
            pixels = torch.stack([x[0] for x in results]) * 255
            meta = [x[1] for x in results]
            repeats = [row['sparse_repeat_map'] for row in batch]
            atomic(out, lambda f: np.savez(f, indices=np.array(indices,dtype='<i8'),
                                          rgb=pixels.round().byte().numpy(), repeats=np.asarray(repeats)))
            report(seal, dict(config_sha256=sha(args.config), artifact_sha256=sha(out),
                              ancestor=ancestor, videos=meta, ffmpeg=version))
            print('native',name,flush=True)
    report(timing, dict(groups=len(chosen),cpu_wall_s=perf_counter()-started))


def verify_shard(seal, artifact, config):
    receipt = read(seal)
    require(receipt['config_sha256']==sha(config) and receipt['artifact_sha256']==sha(artifact),
            f'Shard identity or bytes changed: {artifact.name}')
    return receipt


def gpu_setup():
    require(os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'), 'Launch via the public GPU wrapper')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


@torch.inference_mode()
def features(args, config):
    start = perf_counter()
    gpu_setup()
    from features import archive_compatible_rgb, encode, load_backbone
    work = RUN/'features'
    work.mkdir(exist_ok=True)
    data, _, groups, pilot, all_ids = task_plan(config)
    chosen = selected(args.stage, groups, pilot, all_ids)
    if args.stage != 'pilot':
        gate = read(RUN/'pilot.json')
        require(gate['pass'] and gate['config_sha256'] == sha(args.config), 'No engineering admission')
        if args.stage == 'full':
            chosen = chosen[args.offset:args.offset+args.limit]
    backbone_path = PROJECT/config['xclip']
    require(sha(backbone_path/'model.safetensors') == config['xclip_sha256'], 'X-CLIP weights changed')
    model = load_backbone(str(backbone_path),'cuda')
    io_s = perf_counter()-start
    service_s = 0
    cache_err = 0
    for ancestor in chosen:
        indices = sorted(groups[ancestor].values())
        name = str(indices[0])
        output, seal = work/f'{name}.npz',work/f'{name}.json'
        if seal.exists():
            cache_err = max(cache_err, verify_shard(seal,output,args.config)['cache_max_difference'])
            continue
        require(shutil.disk_usage(RUN).free >= config['minimum_free_bytes'], 'Disk floor reached. Stop and report.')
        stage_start=perf_counter()
        inp = RUN/'rgb'/f'{name}.npz'
        verify_shard(inp.with_suffix('.json'),inp,args.config)
        with np.load(inp,allow_pickle=False) as f:
            require(f['indices'].tolist()==indices, 'RGB indices moved')
            pixels=torch.from_numpy(f['rgb']).float().div_(255)
            repeat=f['repeats'].tolist()
        input_io_s = perf_counter()-stage_start
        io_s += input_io_s
        stage_start=perf_counter()
        values=[]
        for view in range(3):
            dense = pixels[:,view]
            pack = torch.stack([item for j, x in enumerate(dense) for item in (x,x[repeat[j]])])
            pack = archive_compatible_rgb(pack.to('cuda'))
            require(pack.flatten(0,1).is_contiguous(memory_format=torch.channels_last), 'X-CLIP RGB layout changed')
            values.append(encode(model,pack)['residual'][::2].cpu())
        group_service_s = perf_counter()-stage_start
        service_s += group_service_s
        gap=(values[0]-data['residual'][indices]).abs().max().item()
        require(gap <= config['feature_replay_tolerance'], f'Re-extracted features differ at shard {name}: {gap:g}')
        cache_err=max(cache_err,gap)
        stage_start=perf_counter()
        atomic(output,lambda f:np.savez(f,indices=np.asarray(indices,dtype='<i8'),residual=torch.stack(values).numpy()))
        record = dict(config_sha256=sha(args.config),artifact_sha256=sha(output),cache_max_difference=gap)
        if RUN.name == RECOVERY_RUN:
            record.update(gpu_service_s=group_service_s, elapsed_io_s=input_io_s+perf_counter()-stage_start)
        report(seal,record)
        io_s += perf_counter()-stage_start
    timing = f'features-full-{args.offset}.json' if args.stage == 'full' else f'features-{args.stage}.json'
    report(RUN/timing,dict(groups=len(chosen),cache_max_difference=cache_err,
           setup_and_io_s=io_s,gpu_service_s=service_s,wall_s=perf_counter()-start,
           peak_allocated_bytes=torch.cuda.max_memory_allocated(),free_bytes=shutil.disk_usage(RUN).free))


def collect_features(config_path, groups, chosen):
    result={}
    for ancestor in chosen:
        wanted=sorted(groups[ancestor].values())
        inp=RUN/'features'/f'{wanted[0]}.npz'
        verify_shard(inp.with_suffix('.json'),inp,config_path)
        with np.load(inp,allow_pickle=False) as f:
            require(f['indices'].tolist()==wanted, 'Feature row association changed')
            result.update(zip(wanted, torch.from_numpy(f['residual']).unbind(dim=1),strict=True))
    return result


@torch.inference_mode()
def score_model(args, config):
    start=perf_counter()
    gpu_setup()
    from train_temporal import make_scoring_model
    from p08_learning import predict
    from ar1_trace import traced
    data,_,groups,pilot,all_ids=task_plan(config)
    chosen=all_ids if args.stage == 'full' else selected(args.stage, groups, pilot, all_ids)
    require(args.seed in (config['seeds'] if args.stage == 'full' else config['seeds'][:1]) and args.arm in ARMS,
            'Wrong frozen endpoint')
    if args.stage != 'pilot':
        gate = read(RUN/'pilot.json')
        require(gate['pass'] and gate['config_sha256']==sha(args.config), 'No engineering admission')
    a3path=RECORD/'A3_SUMMARY_20261213.json'
    require(sha(a3path)==config['a3_summary_sha256'], 'A3 freeze metadata changed')
    a3_config = RECORD/'A3_CONFIG_20261213.json'
    a3 = read(a3path)
    require(sha(a3_config) == a3['config_sha256'], 'A3 source run configuration changed')
    stamp, rec, archive_ids, archive, cal, cuts = model_reference(
        a3, read(SUMMARY), read(a3_config)['run'], args.seed, args.arm)
    options = dict(atan_backward='triton' if args.arm.endswith('d1') else 'torch')
    model=make_scoring_model(args.arm,data,2.0,**options).cuda().eval()
    checkpoint=torch.load(stamp/'checkpoint.pt',map_location='cpu',weights_only=True)
    require(checkpoint['update'] == 918 and checkpoint['initial_sha256'] == rec['initial_sha256']
            and all(checkpoint['key'][k] == value for k, value in dict(seed=args.seed, arm=args.arm,
                cache_sha256=config['cache_sha256']).items()), 'Checkpoint payload identity')
    model.load_state_dict(checkpoint['model'])
    folder=RUN/('diagnostic-scores' if args.diagnostics_only else f'score-{args.stage}')
    folder.mkdir(exist_ok=True)
    root=folder/f'{args.seed}-{args.arm}'
    if root.with_suffix('.json').exists():
        verify_shard(root.with_suffix('.json'),root.with_suffix('.npz'),args.config)
        return
    feature=collect_features(args.config,groups,chosen)
    actual=np.asarray(sorted(feature),dtype='<i8')
    expected=subset(archive_ids,archive,actual)
    table=np.full((len(actual),3),np.nan,dtype=np.float32)
    diag={}
    io=perf_counter()-start
    gpu=0.
    controls=[]
    for begin in range(0,len(archive_ids),8):
        batch=archive_ids[begin:begin+8].tolist()
        loc=[j for j,i in enumerate(batch) if i in feature]
        if not loc:
            continue
        positions=actual.searchsorted(np.asarray(batch)[loc])
        diagnostics=args.diagnostics_only or args.stage in ('pilot', 'recovery') or args.seed in config['diagnostic_seeds']
        packs=[]
        for v in range(3):
            x=data['residual'][batch]
            x[loc]=torch.stack([feature[batch[j]][v] for j in loc])
            packs.append(x.cuda())
        t=perf_counter()
        for v,x in enumerate(packs):
            score=predict(args.arm,model,x)[0].cpu().numpy()
            table[positions,v]=score[loc]
            if diagnostics:
                observed, stats=traced(model,packs[0],x)
                gap=np.max(np.abs(observed.cpu().numpy()-score))
                require(gap<=config['replay_tolerance'], 'Observation changed a logit')
                controls.append(float(gap))
                for k,z in stats.items():
                    diag.setdefault(k,np.zeros((len(actual),3,*z.shape[1:]),dtype=np.float32))
                    diag[k][positions,v]=z[loc]
        gpu+=perf_counter()-t
    require(np.isfinite(table).all(), 'Nonfinite or incomplete logit matrix')
    max_abs=float(np.max(np.abs(table[:,0]-expected)))
    require(max_abs<=config['replay_tolerance'],f'Original replay max {max_abs:g} exceeds tolerance')
    for cut in cuts.values():
        require(np.array_equal(table[:,0]>cut,expected>cut),'Original replay decision changed')
    if args.diagnostics_only:
        baseline=RUN/'score-full'/f'{args.seed}-{args.arm}.npz'
        verify_shard(baseline.with_suffix('.json'),baseline,args.config)
        with np.load(baseline,allow_pickle=False) as f:
            require(np.array_equal(f['indices'],actual) and np.array_equal(f['calibration'],cal)
                    and np.array_equal(f['logits'],table), 'Diagnostic replay changed frozen scores')
    atomic(root.with_suffix('.npz'),lambda f:np.savez(f,indices=actual,logits=table,calibration=cal,**diag))
    report(root.with_suffix('.json'),dict(config_sha256=sha(args.config),artifact_sha256=sha(root.with_suffix('.npz')),
           seed=args.seed,arm=args.arm,checkpoint_sha256=rec['checkpoint_sha256'],scores_sha256=rec['scores_sha256'],
           views=VIEWS,rows=len(actual),indices_le_i64=array_sha(actual),thresholds=cuts,max_clean_replay=max_abs,
           zero_threshold_flips=True,max_hook_replay=max(controls,default=None),gpu_service_s=gpu,setup_and_io_s=io,
           wall_s=perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
           free_bytes=shutil.disk_usage(RUN).free))


def admit(args,config):
    data,_,groups,pilot,_=task_plan(config)
    expected=sorted(i for a in pilot for i in groups[a].values())
    require(len(expected)==36, 'Pilot triplet count')
    res=[]
    for arm in ARMS:
        base=RUN/'score-pilot'/f"101-{arm}"
        row=verify_shard(base.with_suffix('.json'),base.with_suffix('.npz'),args.config)
        require(row['rows']==36 and row['indices_le_i64']==array_sha(expected)
                and row['max_clean_replay']<=config['replay_tolerance'] and row['zero_threshold_flips']
                and row['max_hook_replay']<=config['replay_tolerance'], 'Pilot replay did not pass')
        res.append(row)
    require(read(RUN/'native-pilot.json')['groups']==12 and read(RUN/'features-pilot.json')['groups']==12,
            'Incomplete native or feature milestone')
    report(RUN/'pilot.json',dict(pass_=True, **{'pass':True}, config_sha256=sha(args.config),
           groups=12, rows=36, indices_le_i64=array_sha(expected), endpoints=res))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config',type=Path)
    ap.add_argument('action',choices=('native','features','score','admit'))
    ap.add_argument('stage',choices=('pilot','recovery','full'))
    ap.add_argument('--offset',type=int,default=0)
    ap.add_argument('--limit',type=int,default=48)
    ap.add_argument('--seed',type=int)
    ap.add_argument('--arm',choices=ARMS)
    ap.add_argument('--diagnostics-only',action='store_true')
    args=ap.parse_args()
    funcs={'native':processes,'features':features,'score':score_model,'admit':admit}
    config=read(args.config)
    if args.diagnostics_only:
        require(args.action=='score' and args.stage=='full' and args.seed in config['diagnostic_seeds'],
                'Diagnostic replay must use a registered full-panel endpoint')
    require(RUN.name in (Path(config['run']).name, 'ar1_codec_pair_v2', 'ar1_codec_pair_v3', RECOVERY_RUN), 'Run identity')
    require(args.stage != 'recovery' or RUN.name == RECOVERY_RUN, 'Recovery stage in wrong run')
    require(all(sha(CODE.parent/name)==digest for name,digest in config['source_manifest'].items()), 'Frozen code dependency changed')
    funcs[args.action](args,config)
