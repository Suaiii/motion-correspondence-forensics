"""Verify an independent microdose run's cohort, working points and main contrast."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
SEEDS = ('17', '29', '43')
ARMS = ('i1d1', 'i1d0')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def group_order(rows):
    if len(rows) % 3:
        raise ValueError('incomplete triplets')
    ordered = []
    for i in range(0, len(rows), 3):
        triplet = rows[i:i+3]
        if tuple(x['role'] for x in triplet) != ROLES or tuple(x['label'] for x in triplet) != (0, 1, 1):
            raise ValueError('unexpected role or class in triplet')
        if len({x['ancestor_id'] for x in triplet}) != 1:
            raise ValueError('mixed ancestors in triplet')
        ordered.append(triplet[0]['ancestor_id'])
    if len(set(ordered)) != len(ordered) or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate ancestor or sample')
    return ordered


def verify(cfg_path, qual, pilot, holdout):
    cfg = read(cfg_path)
    run = read(holdout/'summary.json')
    stats = read(holdout/'aggregate.json')
    data = read(holdout/'detail.json')
    p = read(pilot/'detail.json')
    if run['stage'] != 'holdout' or p['stage'] != 'pilot':
        raise ValueError('incorrect run stage')
    if run['config_sha256'] != sha(cfg_path) or stats['config_sha256'] != sha(cfg_path):
        raise ValueError('unexpected configuration hash')
    if run['detail_sha256'] != sha(holdout/'detail.json') or stats['detail_sha256'] != run['detail_sha256']:
        raise ValueError('detail hash mismatch')
    if not run['zero_phase']['passed'] or not run['delivery']['checks_pass']:
        raise ValueError('run failed admission')
    selected = group_order(data['rows'])
    pilot_groups = set(group_order(p['rows']))
    exclusion = []
    for entry in cfg['exposed']:
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('exclusion receipt changed')
        exclusion.append({r['ancestor_id'] for r in jsonl(entry['path'])})
    if len(pilot_groups) != cfg['ancestors']['pilot'] or not pilot_groups <= exclusion[0]:
        raise ValueError('unexpected pilot cohort')
    extra=[]
    for e in cfg.get('engineering_exclusions',[]):
        if sha(e['path'])!=e['sha256']: raise ValueError('engineering exclusion changed')
        t={r['ancestor_id'] for r in read(e['path'])['rows']}
        if len(t)!=e['expected_groups'] or any(t&z for z in [*exclusion,*extra]): raise ValueError('engineering exclusion cohort mismatch')
        extra.append(t)
    if any(set(selected)&x for x in [*exclusion,*extra]) or set(selected)&pilot_groups:
        raise ValueError('exposed material in the replication')
    ok_rows = {r['sample_id']:r for r in jsonl(qual) if r.get('eligible') and r['split']=='development_test'}
    eligible = {r['ancestor_id'] for r in ok_rows.values()}.difference(*exclusion,*extra)
    salted = cfg['selection_salts']['holdout']
    expect = sorted(eligible, key=lambda k: hashlib.sha256(f'{salted}:{k}'.encode()).digest())[:cfg['ancestors']['holdout']]
    if len(eligible) != 880-sum(map(len,extra)) or len(selected) != cfg['ancestors']['holdout'] or expect != selected:
        raise ValueError('independent cohort does not match frozen hash order')
    for row in data['rows']:
        q = ok_rows[row['sample_id']]
        if q['ancestor_id'] != row['ancestor_id'] or q['archive_role'] != row['role'] or q['label'] != row['label']:
            raise ValueError('row provenance mismatch')
    roles = np.array([r['role'] for r in data['rows']]); n = len(roles)
    audited = 0
    rechecked = 0
    for name in data['delivery_detail'][0]:
        delta = float(name.rsplit('_',1)[1]); radius = cfg['dose_relative_tolerance']
        masks = []
        for r in data['delivery_detail']:
            d = r[name]
            in_band = abs(d['dose']/delta-1)<=radius
            has_direction = name.startswith('noise') or d['source_direction_mae']>=delta
            physical_ok=not d.get('insufficient_symmetric_headroom',False) and abs(d.get('signed_mean',0.))<=1e-5
            if d['eligible'] != (in_band and has_direction and physical_ok): raise ValueError('delivery mask mismatch')
            if d['eligible'] and not (d['feature_mae'][2]>0): raise ValueError('nonzero dose did not reach features')
            masks.append(d['eligible'])
        masks = np.array(masks)
        for r in ROLES:
            if int((masks&(roles==r)).sum())!=run['delivery']['valid_by_role'][name][r]:
                raise ValueError('role gate mismatch')
        for seed in SEEDS:
            for arm in ARMS:
                x = data['scores'][seed][arm]
                y = data['archive'][seed][arm]
                z = p['archive'][seed][arm]
                if y['cuts'] != z['cuts'] or y['cal_iqr'] != z['cal_iqr']:
                    raise ValueError('pilot and independent calibration differ')
                if len(x['zero'])!=n or len(x[name])!=n or np.max(np.abs(np.array(x['zero'])-np.array(y['clean_archive'])))>cfg['zero_tolerance']:
                    raise ValueError('zero-phase checksum tolerance failed')
                for a,cut in y['cuts'].items():
                    for role in ('all', *ROLES):
                        q = np.ones(n,bool) if role=='all' else roles==role
                        arm_key = 'snn' if arm=='i1d1' else 'continuous'
                        flips = (np.array(x['zero'])>cut)!=(np.array(x[name])>cut)
                        ref = stats['result'][name][a][role]['requested']['seeds'][seed][arm_key]
                        if ref['total_flips'] != int((flips&q).sum()): raise ValueError('aggregated flip count mismatch')
                        audited+=1
    key=f"phase_{max(cfg['dose_levels']):g}"
    for seed in SEEDS:
        zero, changed, margin = {}, {}, {}
        for arm in ARMS:
            obj=data['scores'][seed][arm]; a=data['archive'][seed][arm]; cut=a['cuts']['0.05']
            base=np.array(obj['zero']); zero[arm]=base>cut; changed[arm]=(np.array(obj[key])>cut)!=zero[arm]
            if ((np.array(a['clean_archive'])>cut)!=zero[arm]).any(): raise ValueError('zero-dose decision changed')
            margin[arm]=abs(base-cut)/a['cal_iqr']
        with_dose=np.array([x[key]['eligible'] for x in data['delivery_detail']]);
        match=with_dose&(zero['i1d1']==zero['i1d0'])&(abs(margin['i1d1']-margin['i1d0'])<=cfg['margin_iqr_gap']);
        v=changed['i1d1'].astype(float)-changed['i1d0']
        for role in ('all', *ROLES):
            select=np.ones(n,bool) if role=='all' else roles==role
            for name, mask in [('requested',select),('clean_margin_matched',select&match)]:
                target=stats['result'][key]['0.05'][role][name]['seeds'][seed]['contrast_pp']
                y=float(np.mean(v[mask])*100) if mask.any() else None
                if target['n']!=int(mask.sum()) or (y is None and target['point'] is not None) or (y is not None and not np.isclose(target['point'],y,rtol=0,atol=1e-12)):
                    raise ValueError('primary matched contrast mismatch')
                rechecked+=1
    return dict(config_sha256=sha(cfg_path),qualification_sha256=sha(qual),
        excluded_groups=[len(x) for x in exclusion],engineering_excluded_groups=[len(x) for x in extra],pilot_groups=len(pilot_groups),
        independent_pool=len(eligible),holdout_groups=len(selected),verified_requested_flip_counts=audited,independent_primary_contrast_checks=rechecked,
        holdout_detail_sha256=run['detail_sha256'],holdout_aggregate_sha256=sha(holdout/'aggregate.json'),
        holdout_selection_sha256=hashlib.sha256('\n'.join(selected).encode()).hexdigest(),
        fixed_working_points=True,recorded_by_role_admission_consistent=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path); p.add_argument('qualification',type=Path)
    p.add_argument('pilot',type=Path); p.add_argument('holdout',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.config,a.qualification,a.pilot,a.holdout),indent=2,allow_nan=False))


if __name__=='__main__': main()
