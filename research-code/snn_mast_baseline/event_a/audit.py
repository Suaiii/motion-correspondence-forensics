"""Read-only CPU integrity audit. No metrics, calibration, retraining or inference."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
import sys
import torch
from common import CELLS, CFG, TRAIN, check, model_dir, read, snapshot
from cache import Cache, VIEWS, verify_output
from engine import (configure, load_checkpoint, model_hash, plan, terminal_check)
from event_model import build


def audit(which):
    check(which in ('train','six_train','first6','all','present',*VIEWS),'audit scope')
    configure()
    code = snapshot()
    check(code==read(TRAIN/'a-version.json'),'version mismatch')
    clean = Cache('clean')
    check(clean.summary==read(TRAIN/'a-clean.json'),'clean identity')
    cells = CELLS[:6] if which in ('first6','six_train') else CELLS
    selected = ('clean',) if which=='first6' else (() if which in ('train','six_train') else
               VIEWS if which in ('all','present') else (which,))
    report = dict(**code, scope=which, n_models=0, checked={}, pending=[], endpoints=[],
                  clean_sha256=clean.seal['sha256'], inference=False, training=False)
    terminals = {}
    ref = {}
    for seed,arm in cells:
        folder = model_dir(seed,arm)
        key = f'{seed}/{arm}'
        if seed not in ref:
            _,order = plan(clean,seed)
            ref[seed] = model_hash(build(seed,arm)),order
        initial, order = ref[seed]
        identity = read(folder/'identity.json')
        check(all(identity[k]==v for k,v in code.items()) and identity['clean_sha256']==clean.seal['sha256']
              and identity['clean_commit']==clean.seal['commit'] and identity['seed']==seed and identity['arm']==arm
              and identity['initial']==initial and identity['epoch_order']==order and
              read(folder.parent/'a-pairing.json')=={k:v for k,v in identity.items() if k!='arm'}, 'pairing '+key)
        end = terminal_check(folder,identity)
        net = build(seed,arm)
        progress = load_checkpoint(folder,identity,net,torch.device('cpu'))
        check(model_hash(net)==end['state_sha256'] and progress['tails']==CFG['epochs'] and
              all(torch.isfinite(p).all().item() for p in net.state_dict().values()),'weights '+key)
        pilot = read(folder/'pilot.json')
        check(pilot['visits']==CFG['pilot'] and pilot['step']==2,'pilot budget')
        for name in ('initial_diagnostics','terminal_diagnostics'):
            stats = read(folder/(name+'.json'))
            check(set(stats)=={'write','conv','norm','levels','gate'} and
                  all(len(r)==8 for obj in stats.values() for r in obj.values()),'diagnostic axes')
            off = stats['levels']['off_grid']
            check(max(off)==0 if arm.endswith('D') else max(off)>0, 'input quantization '+key)
            for t in range(8):
                check(abs(sum(stats['levels'][f'bin_{i}'][t] for i in range(5))-1)<1e-5,'level counts')
        terminals[seed,arm] = end
        report['n_models']+=1
        report['endpoints'].append(dict(seed=seed,arm=arm,steps=end['steps'],visits=end['visits'],
                       checkpoint_sha256=end['sha256'],state_sha256=end['state_sha256'],
                       train_s=end['train_seconds'],examples_per_sec=end['examples_per_sec']))
    check(len({r[0] for r in ref.values()})==len(ref),'different seeds repeated initialization')
    probe = read(model_dir(17,'OD')/'paired_probe.json')
    check(probe['n']==CFG['pilot'] and all(sum(probe['paired'][k]['changed_fraction'][2:])>0
          for k in ['write','conv','norm','levels']), 'paired diagnostic')
    scale_id = None
    for view in selected:
        emitted = [(model_dir(s,c)/(view+'.ready.json')).is_file() for s,c in cells]
        if which=='present' and not any(emitted) and view!='clean':
            report['pending'].append(view)
            continue
        check(all(emitted),'missing predictions '+view)
        target = clean if view=='clean' else Cache(view,clean=clean)
        check(target.summary==read(TRAIN/('a-'+view+'.json')),'cache identity '+view)
        if view.startswith('scale'):
            check(scale_id in (None,target.summary['id_sha256']),'scale row pairing')
            scale_id=target.summary['id_sha256']
        files = {}
        for (s,c),end in terminals.items():
            files[f'{s}/{c}'] = verify_output(model_dir(s,c),target,end['identity'],end)['sha256']
        report['checked'][view]=dict(**target.summary,outputs=files)
        target.unchanged()
    clean.unchanged()
    check(not torch.cuda.is_initialized(),'audit touched GPU')
    return dict(**report,verified=True)


if __name__=='__main__':
    print(json.dumps(audit(sys.argv[1]),sort_keys=True,allow_nan=False))
