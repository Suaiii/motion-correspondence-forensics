"""Cross-check exported aggregates; original binary and JSON digests refer to cloud files."""
from hashlib import sha256
import json
import sys
from math import isclose

from tables import ROOT, ARMS, CONFIG, SEEDS, HELD, load, verify


def digest(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())['cloud_sha256']


def canonical_digests():
    # Reverse only the display indentation added by the export. Exactly two
    # early examples conceal a device ID; those must be checked at the source.
    redacted = {'first_train','first_updates'}
    paths = sorted(ROOT.glob('*.json'))
    assert redacted <= {p.stem for p in paths}
    for path in paths:
        body = load(path.stem)
        canonical = json.dumps(body,allow_nan=False,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n'
        if path.stem in redacted:
            assert 'GPU-redacted' in canonical
        else:
            assert sha256(canonical.encode()).hexdigest()==digest(path.stem),path.name
    print('reconstructed',len(paths)-len(redacted),'original JSON payload digests; excluded two redacted pilots')


def main(stage):
    assert stage in ('paired','full')
    canonical_digests()
    a = load('train_a')
    assert a['verified'] and a['n_models']==24 and not a['pending'] and a['scope']=='all'
    assert a['contract_sha256']==sha256((ROOT.parent/'run.json').read_bytes()).hexdigest()
    assert a['config_sha256']==sha256((ROOT.parent/'a/config.json').read_bytes()).hexdigest()
    assert a['plan_sha256']==sha256((ROOT.parent/'PLAN.md').read_bytes()).hexdigest()
    assert a['preregistration']==sha256((ROOT.parent/'a/PROTOCOL.md').read_bytes()).hexdigest()
    arms = ARMS[:8]
    keys = {f'{s}/{m}' for s in SEEDS for m in arms}
    resources = verify('clean_resources',load('clean_receipt')['files']['resources'])
    assert digest('clean_resources') == load('paired_receipt')['files']['resources']
    assert set(resources) == keys and len(a['endpoints'])==len(keys)
    assert len({r['state_sha256'] for r in a['endpoints']})==len(keys)
    for r in a['endpoints']:
        ref = resources[f"{r['seed']}/{r['arm']}"]
        assert r['checkpoint_sha256']==ref['sha256'] and r['steps']==1880 and r['visits']==ref['n']==120000
        assert r['train_s']==ref['train_s'] and ref['commit']==a['commit']
    for view in CONFIG['views']:
        v = a['checked'][view]
        pack = load(view+'_cache')
        assert pack['verified'] and v['sha256']==pack['sha256'] and pack['n']==v['n']
        assert set(v['outputs'])==keys and not v['missing_named']
        assert v['scored']==pack['n']-(12000 if view=='clean' else 0)
        assert v['sha256']==load('references_receipt')['views'][view]
    assert a['checked']['scale320']['id_sha256']==a['checked']['scale480']['id_sha256']
    for tag in ('retained','input_path'):
        seal = load(tag+'_receipt')
        assert seal['verified'] and seal['parent']==digest('paired_receipt')
        verify(tag+'_summary',seal['summary'])
    assert all(resources[k]['sha256']==h for k,h in load('input_path_receipt')['weights'].items())
    assert digest('render_all') == load('drift_media')['render']
    assert load('drift_media')['views']=={v:a['checked'][v]['sha256'] for v in ('clean','crf32')}
    print('reconciled 24 terminal weights, 96 outputs and media, input and retention summaries')
    if stage=='full':
        complete(a,keys)


def complete(a,keys):
    an = load('train_an')
    masks = load('mask_seals')
    assert an['verified'] and masks['verified'] and an['commit']==masks['commit']
    assert an['main_commit']==a['commit'] and an['config_sha256']==a['config_sha256']
    assert an['control_sha256']==sha256((ROOT/'PROTOCOL.md').read_bytes()).hexdigest()
    all_keys = keys | {f'{s}/AN' for s in SEEDS}
    for group,selected in [(an,all_keys-keys), (masks,all_keys)]:
        want = {(key,v) for key in selected for v in CONFIG['views']}
        have = {(f"{m['seed']}/{m['arm']}",m['view']) for m in group['endpoints']}
        assert want==have and len(want)==len(group['endpoints'])
    rec = load('full_receipt')
    assert rec['checked'] and rec['arms']==ARMS and rec['seeds']==SEEDS
    assert rec['views']==load('paired_receipt')['views'] and rec['files']['references']==digest('references_references')
    # The standalone reference table is shared byte-for-byte; do not make a
    # second copy under full_references merely because the panel is complete.
    table = {k:verify('full_'+k,v) for k,v in rec['files'].items() if k not in ('cells','references')}
    assert set(table['resources'])==all_keys
    for k,v in load('clean_resources').items():
        assert table['resources'][k]==v
    for arm,stats in load('clean_means')['clean'].items():
        assert stats==table['means']['clean'][arm]
    for pair,info in load('retained_summary').items():
        left,right = pair.split('-')
        diff = table['means']['crf32'][left]['raw']['recall'] - table['means']['crf32'][right]['raw']['recall']
        assert abs(sum(q['contribution'] for q in info.values())-diff)<1e-12
    for name in ('drift','repair','motionfull','pairs','mask_groups','overlap'):
        s = load(name+'_receipt')
        assert s['verified']
        verify(name+'_summary',s['summary'])
    overlap = load('overlap_receipt')
    assert overlap['models']==29 and overlap['parent']==digest('full_receipt')
    for arm, info in load('overlap_summary').items():
        for panel,fixed,equal in [('clean_crf32','clean','equal_clean'),('crf32','crf32','equal_crf32')]:
            expected = (table['means'][panel][arm]['raw'] if arm in ARMS
                        else load('references_references')[panel][arm])
            assert abs(info['held'][fixed]-expected['recall'])<1e-12
            assert abs(info['held'][equal]-expected['eq'])<1e-12
            assert abs(info['real'][fixed]-expected['fpr'])<1e-12
            assert abs(info['real'][equal]-.05)<1e-12
    assert load('drift_receipt')['media']==digest('drift_media')
    assert load('drift_receipt')['source']==digest('full_receipt')
    assert load('mask_groups_receipt')['parent']==digest('masks_receipt')
    assert load('mask_groups_receipt')['n']==108
    m = load('masks_receipt')
    assert m['release']==digest('mask_seals') and m['empty_flips']==0 and m['empty_max_abs']<1e-5
    assert m['n_endpoints']==108 and m['n_scores_per_mask']==sum(x['n'] for x in masks['endpoints'])
    for tag in ('masks','score','exfull'):
        s = load(tag+'_receipt')
        assert s['verified']
        for k,v in s['files'].items():
            if k not in ('cells','details'):
                verify(tag+'_'+k,v)
    s = load('score_receipt')
    audit = load('compare')
    assert s['paired_receipt']==digest('full_receipt') and s['draws']==CONFIG['resamples']
    assert audit['verified'] and audit['score_receipt_sha256']==digest('score_receipt')
    assert audit['direct']['checked']==17550 and audit['intervals']['checked']==228
    health = load('health')
    assert set(health['models'])==all_keys and health['verified']
    assert sum(q['n_updates'] for q in health['models'].values())==1880*len(all_keys)
    wall = load('wall')
    assert wall['verified'] and wall['health']==digest('health') and wall['masks']==digest('mask_seals')
    assert len(wall['logs'])==54 and wall['periods']['all']['n']==150
    for metric in ('train_s','predict_s'):
        assert isclose(sum(z[metric] for z in health['totals'].values()),wall['periods']['models'][metric])
    plot = load('figure_full')
    assert plot['verified'] and plot['stage']=='full'
    assert plot['sha256']==sha256((ROOT/'full_comparison.png').read_bytes()).hexdigest()
    assert plot['sources']=={k:digest(k+'_receipt') for k in ('full','references','motionfull')}
    for k in ('raw','fusion'):
        scores=load('score_'+k)
        for panel,item in scores['J'].items():
            for name in ('recall','fpr'):
                contrast=scores['SD-OD'][panel][name]['point']-scores['SC-OC'][panel][name]['point']
                assert abs(contrast-item[name]['point'])<1e-12
    for variant,entry in table['resources'].items():
        assert isclose(entry['train_s'],health['models'][variant]['train_s'])
    for k in ('clean','crf32'):
        for arm in ARMS:
            cell = table['means'][k][arm]['raw']
            assert all(0<=cell['source'][g]<=1 for g in HELD)
            assert abs(cell['recall']-load('score_raw')[arm][k]['recall']['point'])<1e-12
    print('reconciled 27 trained models, all reports, direct checks, paired intervals and 108 mask outputs')


if __name__=='__main__':
    main(sys.argv[1])
