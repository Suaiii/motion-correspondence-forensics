"""CPU admission against archived B4, A-R1 source timing and A-R2 paired features."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from contract import (A2,B4,CELLS,CFG,CONTRACT,DIRS,PARTS,R2,R7,REF,ROLES,RUN,S,check,digest,
                      label,layout,old,read,report,same,sealed,sha,sources,space,training,validate_snapshot)


def media(views,parts,ledger,data,paired,grid):
    spec = CONTRACT['AR2']
    folder = Path(spec['input_features'])
    raw,features,receipts = [],[],[]
    exact = 0
    dev = parts['development_test']
    for group in sorted(sorted(v) for v in dev[grid].T.tolist()):
        key = str(group[0])
        for sub,hashes in [('rgb',raw),('features',features)]:
            path = folder.parent/sub/(key+'.npz')
            seal = path.with_suffix('.json')
            meta = read(seal)
            receipts.append(sha(seal))
            check(meta['config_sha256']==spec['config_sha256'],'A-R1 config')
            hashes.append(sha(path,meta['artifact_sha256']))
            with np.load(path,allow_pickle=False) as f:
                same(f['indices'],group,'view group')
                if sub=='features':
                    x = f['residual']
                    check(x.shape==(3,3,8,7,14,14) and x.dtype==np.float32 and meta['cache_max_difference']==0
                          and np.array_equal(x[[0,2]],paired[np.ix_([0,2],np.searchsorted(dev,group))]) and
                          np.array_equal(x[0],data['residual'][group].numpy()),'feature alignment')
                    continue
                check(f['repeats'].tolist()==[data['rows'][i]['sparse_repeat_map'] for i in group],'repeat map')
            for i,video in zip(group,meta['videos'],strict=True):
                v = views[i]
                row = ledger[v['sample_id']]
                check(meta['ancestor']==v['ancestor_id'] and all(v[k]==video[k] for k in ('sample_id','ancestor_id','role'))
                      and row['source_video_id']==video['source_video_id'] and video['source_sha256']==v['media_sha256']
                      and v['time_base']==video['time_base'] and video['source_rate']==row['stream']['avg_frame_rate'], 'source')
                pts = list(map(Fraction,video['relative_pts']))
                first,tb = Fraction(video['first_pts']),Fraction(video['time_base'])
                out = video['outputs']['32']
                check(len(pts)==video['frame_count']==out['frame_count'] and pts[0]==0 and
                      all(b>a for a,b in zip(pts,pts[1:])) and digest('\n'.join(video['relative_pts']).encode())==video['pts_sha256']
                      and first==row['window_start_pts']*tb and out['relative_pts_match'] and
                      all(first+pts[a]==p*tb for a,p in zip(row['dense_ordinals'],row['dense_pts'],strict=True)),'PTS')
                check(len(video['brackets'])==8,'time steps')
                for t,(lo,hi,weight) in enumerate(video['brackets']):
                    w = Fraction(weight)
                    check(0<=lo<=hi<len(pts) and hi-lo<=1 and 0<=w<=1 and
                          (1-w)*pts[lo]+w*pts[hi]==Fraction(t,8),'interpolation')
                if 'exact_grid_match' in out:
                    check(out['exact_grid_match'] and out['geometry']==video['geometry'] and
                          out['duration']==video['duration'],'CRF32 geometry')
                    exact += 1
    rgb,feat,seals = [digest(''.join(a).encode()) for a in (raw,features,receipts)]
    check(rgb==CFG['rgb_ordered_sha256'] and feat==R2['ordered_feature_sha256']==
          spec['features_sha256_of_concatenated_hex_ascending_numeric_stem'] and len(raw)==len(features)==993,'shard seals')
    return dict(groups=len(raw),rgb_sha256=rgb,feature_sha256=feat,seal_sha256=seals,
                pts_and_brackets=2979,explicit_grid_and_geometry=exact,relative_pts_only=2979-exact)


def main():
    start = perf_counter()
    free = space()
    torch.set_num_threads(1)
    snap = validate_snapshot()
    ref = R7['inputs']['input_hashes']
    archive = sealed(S['b4_archive'],S['b4_receipt_sha256'])
    cfg = sealed(B4/'research/records/2026-12-04-snn-propagation/optimization-b/B4_CONFIG.json',S['b4_config_sha256'])
    sha(B4/'frozen-trainer/OVERNIGHT_TRAIN_CONFIG_20261213.json',cfg['train_config_sha256'])
    deps = B4/'dependencies.sha256'
    sha(deps,archive['cloud_sha256']['dependencies.sha256'])
    lines = deps.read_text().splitlines()
    check(len(lines)==144 and ref['views_sha256']==archive['cloud_sha256']['views.json'] and
          cfg['qualification_sha256']==ref['qualification_sha256'] and ref['indices']==S['source_index'],'B4 receipts')
    for line in lines:
        h,file = line.split(maxsplit=1)
        sha(file.lstrip('*'),h)
    views,parts = sources()
    sha(S['dense'],S['dense_sha256'])
    ledger_path = Path(S['dense']).with_name('qualification.jsonl')
    sha(ledger_path,cfg['qualification_sha256'])
    with ledger_path.open() as f:
        ledger = {r['sample_id']:r for r in map(json.loads,f) if r['eligible']}
    data = torch.load(S['dense'],weights_only=True,map_location='cpu',mmap=True)
    check(data['source']['exact_grid'] and data['residual'].shape==(4597,8,7,14,14) and
          data['residual'].dtype==torch.float32,'exact cache')
    for i,v in views.items():
        r = data['rows'][i]
        o = ledger[v['sample_id']]
        check(all(o[k]==value for k,value in r.items()) and v['media_sha256']==o['expected_sha256'] and
              v['native_pts']==o['dense_pts'] and v['window_start_pts']==o['window_start_pts'] and
              v['time_base']==o['stream']['time_base'] and v['role']==r['archive_role'] and v['role'] in ROLES and
              v['label']==int(v['role']!='real') and all(v[k]==r[k] for k in ('sample_id','ancestor_id','split','label')),f'view {i}')
    overlaps = {}
    for key in ('ancestor_id','sample_id','media_sha256','original_rgb_sha256'):
        groups = [{views[i][key] for i in ids} for ids in parts.values()]
        overlaps[key] = sum(map(len,groups))-len(set.union(*groups))
        check(not overlaps[key],key)
    for name,n in zip(PARTS,(399,400,993),strict=True):
        ids = parts[name]
        roles = ROLES[:1] if name=='calibration' else ROLES
        check(len({views[i]['ancestor_id'] for i in ids})==n and
              all(len({views[i]['ancestor_id'] for i in ids if views[i]['role']==r})==n for r in roles),'role coverage')
        for batch in np.array_split(ids,32):
            check(torch.isfinite(data['residual'][batch]).all(),'finite inputs')
        for bad in (ids[::-1],ids[:-1],np.r_[ids[0],ids[:-1]],ids+1):
            try:
                same(bad,ids,'negative')
            except ValueError:
                continue
            raise AssertionError('bad row order accepted')
    check(Path(R2['run'])==A2.resolve() and R2['views']==['original','crf23','crf32'],'A-R2 receipt')
    ar = sealed(A2/'inputs.json',R2['input_manifest_sha256'])
    check(ar['views']==R2['views'] and ar['paired_sha256']==R2['paired_feature_sha256'] and
          ar['commit']==R2['execution_commit'] and ar['features_sha256']==R2['ordered_feature_sha256'],'A-R2 inputs')
    same(ar['cal'],parts['calibration'],'calibration')
    same(ar['dev'],parts['development_test'],'development')
    grids = {n:layout(n,views,parts) for n in CFG['dev']}
    check(all(grids[n].tolist()==ar['layout'][str(n)] for n in grids) and
          set(map(tuple,grids[989].T))<set(map(tuple,grids[993].T)),'nested panels')
    sha(A2/'paired.npy',R2['paired_feature_sha256'])
    paired = np.load(A2/'paired.npy',mmap_mode='r',allow_pickle=False)
    check(paired.shape==(3,2979,8,7,14,14) and paired.dtype==np.float32 and np.isfinite(paired[2]).all(),'paired tensor')
    audit = media(views,parts,ledger,data,paired,grids[993])
    print('matched windows',audit,flush=True)
    # Confirm both archived working points per role and view, without evaluating P or C.
    historic = sealed(A2/'results.json',R2['sha256']['results.json'])
    trains = {d:digest(training(views,parts,d).astype('<i8').tobytes()) for d in DIRS}
    endpoints = {}
    for cell in CELLS:
        s,d,arm = cell
        tag = label(cell)
        name = tag+'-D'
        e = REF[name]
        base = B4/'models'/name
        info = sealed(base/'complete.json',e['receipt_sha256'])
        w = base/'latest.pt'
        sha(w,e['checkpoint_sha256'])
        state = torch.load(w,map_location='cpu',weights_only=True,mmap=True)
        identity = dict(seed=s,direction=d,arm=arm,regime='D',config_sha256=S['b4_config_sha256'],
                        order=R7['inputs']['training_identity'][f'{s}-{d}']['order'],view_order='original-only',lr=e['lr'])
        check(all(state['identity'][k]==info[k]==v for k,v in identity.items()) and e['order']==info['order'] and
              info['initial_sha256']==state['initial']==e['initial_sha256'] and state['step']==info['steps']==612 and
              state['visits']==info['visits']==38560 and state['short_visits']==0 and state['next_batch'] is None and
              all(torch.isfinite(t).all() for t in state['model'].values()) and
              all(archive['models'][name][k]==e[k] for k in ('receipt_sha256','checkpoint_sha256','scores_sha256')),'checkpoint')
        cal,raw,u = old(cell,parts)
        cuts = np.sort(cal)[[-21,-5]].tolist()
        check(cuts==info['cutoffs'],'cutoffs')
        for n,grid in grids.items():
            by_key = historic['panels'][str(n)]['absolute']
            for mode,cut in zip(('0.05','0.01'),cuts,strict=True):
                for view,scores in [('original',raw),('crf32',u)]:
                    for role,ix in zip(ROLES,grid,strict=True):
                        v = by_key[f'{d}/{arm}/fixed{mode}/{view}/{role}']['by_seed'][historic['seeds'].index(s)]
                        check(abs((scores[ix]>cut).mean()-v)<1e-12,'archived decision count')
        endpoints[tag] = dict(**e,ar2_sha256=sha(A2/'models'/(name+'.npz')),checks=24)
    report(RUN/'inputs.json',dict(commit=RUN.name,status='pass',snapshot=snap,dependencies=len(lines),
           inputs=ref,calibration=400,panel=[989,993],cross_split_overlap=overlaps,row_negatives=12,
           training_ids_sha256=trains,media=audit,paired_sha256=R2['paired_feature_sha256'],
           archived_rate_checks=288,models=endpoints,free_start=free,free_end=space(),seconds=perf_counter()-start))
    print('CPU admission passed',flush=True)


if __name__=='__main__':
    main()
