"""Verify and reference the interrupted A-R1 run, then admit the first missing group."""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from ar1_panel import ARMS, VIEWS, array_sha, model_reference, subset
from ar1_run import RECORD, RECOVERY_RUN, RUN, selected, task_plan, verify_shard
from core import PROJECT, ROLES, SUMMARY, read, report, require, sha


def check_native(seal, config_path, data, lookup, ancestor, group):
    out = seal.with_suffix('.npz')
    receipt = verify_shard(seal, out, config_path)
    indices = sorted(group.values())
    require(int(seal.stem) == min(indices) and receipt['ancestor'] == ancestor,
            'Native group identity changed')
    with np.load(out, allow_pickle=False) as f:
        require(f['indices'].tolist() == indices and f['rgb'].shape == (3, 3, 8, 3, 224, 224)
                and f['rgb'].dtype == np.uint8, 'Native RGB axes or indices changed')
        require(f['repeats'].tolist() == [data['rows'][i]['sparse_repeat_map'] for i in indices],
                'Native repeat map differs from the frozen cache')
    for video, i in zip(receipt['videos'], indices, strict=True):
        row = data['rows'][i]
        source = lookup[row['sample_id']]
        require(video['role'] == row['archive_role'] and video['ancestor_id'] == ancestor
                and all(video[k] == row[k] for k in ('sample_id', 'source_video_id'))
                and video['source_sha256'] == row['expected_sha256']
                and video['time_base'] == source['stream']['time_base']
                and video['source_rate'] == source['stream']['avg_frame_rate']
                and all(video['geometry'][k] == source['stream'][k] for k in ('width','height','pix_fmt')),
                'Native source identity or geometry changed')
        relative = list(map(Fraction, video['relative_pts']))
        first, time_base = Fraction(video['first_pts']), Fraction(video['time_base'])
        require(len(relative) == video['frame_count'] and relative[0] == 0
                and all(b > a for a, b in zip(relative, relative[1:]))
                and hashlib.sha256('\n'.join(video['relative_pts']).encode()).hexdigest() == video['pts_sha256']
                and first == source['window_start_pts'] * time_base
                and all(first + relative[a] == p * time_base for a,p in
                        zip(source['dense_ordinals'], source['dense_pts'], strict=True)),
                'Native PTS do not match the frozen cache')
        for step, (lo, hi, w) in enumerate(video['brackets']):
            weight = Fraction(w)
            require(0 <= lo <= hi < len(relative) and hi-lo <= 1 and 0 <= weight <= 1
                    and relative[lo] * (1-weight) + relative[hi] * weight == Fraction(step, 8),
                    'Native interpolation mapping changed')
        require(len(video['brackets']) == 8 and set(video['outputs']) == {'23','32'}
                and all(v['relative_pts_match'] and v['frame_count'] == len(relative)
                        for v in video['outputs'].values()), 'Transcode PTS receipt failed')
    require({v['role'] for v in receipt['videos']} == set(ROLES), 'Incomplete native triplet')
    return receipt


def check_feature(seal, config_path, config, data, indices):
    out = seal.with_suffix('.npz')
    receipt = verify_shard(seal, out, config_path)
    with np.load(out, allow_pickle=False) as f:
        require(f['indices'].tolist() == indices and f['residual'].shape == (3,3,8,7,14,14)
                and np.isfinite(f['residual']).all(), 'Pilot feature axes or identity changed')
        gap = float(np.abs(f['residual'][0] - data['residual'][indices].numpy()).max())
        require(gap == receipt['cache_max_difference'] <= config['feature_replay_tolerance'],
                'Clean features disagree with frozen cache')
    return receipt


def check_scores(folder, config_path, config, indices):
    a3 = read(RECORD/'A3_SUMMARY_20261213.json')
    a3_path = RECORD/'A3_CONFIG_20261213.json'
    require(sha(a3_path) == a3['config_sha256'], 'A3 run configuration changed')
    original, run = read(SUMMARY), read(a3_path)['run']
    endpoints = []
    for arm in ARMS:
        out = folder/f'101-{arm}.npz'
        receipt = verify_shard(out.with_suffix('.json'), out, config_path)
        _, frozen, ids, archive, cal, cuts = model_reference(a3, original, run, 101, arm)
        expected = subset(ids, archive, indices)
        with np.load(out, allow_pickle=False) as f:
            logits = f['logits']
            require(f['indices'].tolist() == indices and logits.shape == (len(indices), 3)
                    and np.isfinite(logits).all() and np.array_equal(f['calibration'], cal),
                    'Replay layout or frozen calibration changed')
            gap = float(np.abs(logits[:,0]-expected).max())
            require(gap == receipt['max_clean_replay'] <= config['replay_tolerance']
                    and all(np.array_equal(logits[:,0] > cut, expected > cut) for cut in cuts.values()),
                    'Frozen replay or threshold decisions changed')
        require(receipt['seed'] == 101 and receipt['arm'] == arm and receipt['rows'] == len(indices)
                and receipt['indices_le_i64'] == array_sha(indices) and tuple(receipt['views']) == VIEWS
                and receipt['thresholds'] == cuts and receipt['zero_threshold_flips']
                and receipt['max_hook_replay'] <= config['replay_tolerance']
                and all(receipt[k] == frozen[k] for k in ('scores_sha256','checkpoint_sha256')),
                'Replay seal or diagnostic control changed')
        endpoints.append(receipt)
    return endpoints


def reuse(config_path, contract_path):
    start = perf_counter()
    config, contract = read(config_path), read(contract_path)
    prior = RUN.with_name(contract['run'])
    require(sha(config_path) == contract['config_sha256'] and
            shutil.disk_usage(RUN).free >= config['minimum_free_bytes'], 'Config identity or disk floor')
    for path, status in contract['exits'].items():
        require((prior/path).read_text().strip() == status, f'Original exit changed: {path}')
    data, lookup, groups, pilot, all_ids = task_plan(config)
    order = pilot + [a for a in all_ids if a not in set(pilot)]
    ids = {a: sorted(groups[a].values()) for a in all_ids}
    recorded = {}
    variants = 0
    paths = []
    for folder in ('rgb','features'):
        expected = contract['progress'][folder]
        names = [str(min(ids[a])) for a in order[:expected['groups']]]
        for suffix in ('.json','.npz'):
            require({p.stem for p in (prior/folder).glob(f'*{suffix}')} == set(names),
                    f'Original {folder} coverage differs from the interruption receipt')
        receipts = []
        for ancestor, name in zip(order, names):
            seal = prior/folder/f'{name}.json'
            if folder == 'rgb':
                record = check_native(seal, config_path, data, lookup, ancestor, groups[ancestor])
                variants += sum(len(row['outputs']) for row in record['videos'])
            else:
                record = check_feature(seal, config_path, config, data, ids[ancestor])
            receipts.append(record['artifact_sha256'])
            paths.extend((seal, seal.with_suffix('.npz')))
        digest = hashlib.sha256(''.join(receipts).encode()).hexdigest()
        require(digest == expected['ordered_sha256'], f'Original {folder} ordered hash differs')
        recorded[folder] = expected
    require(variants == contract['verified_pts_receipts'], 'PTS checks incomplete')
    next_group = order[recorded['rgb']['groups']]
    source = lookup[data['rows'][groups[next_group]['real']]['sample_id']]
    require(min(ids[next_group]) == contract['next_group_min_index'] == 3303
            and sha(PROJECT/source['path']) == source['expected_sha256'] == contract['source_sha256']
            and len(order)-recorded['rgb']['groups'] == contract['remaining'],
            'First unfinished native source differs')
    pilot_indices = sorted(i for a in pilot for i in ids[a])
    endpoints = check_scores(prior/'score-pilot', config_path, config, pilot_indices)
    gate = read(prior/'pilot.json')
    require(gate['pass'] and gate['config_sha256'] == sha(config_path) and gate['endpoints'] == endpoints
            and gate['groups'] == len(pilot) and gate['rows'] == 36
            and gate['indices_le_i64'] == array_sha(pilot_indices), 'Pilot admission changed')
    require(read(prior/'native-pilot.json')['groups'] == read(prior/'features-pilot.json')['groups'] == 12,
            'Bad pilot timing coverage')
    paths.extend(prior/name for name in ('pilot.json','pilot.exit','pilot.log','native-pilot.json','features-pilot.json'))
    paths.extend((prior/'score-pilot').iterdir())
    # The new run owns these references. Every writer checks the seal before its atomic writes.
    for source_path in paths:
        dest = RUN/source_path.relative_to(prior)
        dest.parent.mkdir(exist_ok=True)
        if dest.is_symlink():
            require(dest.resolve() == source_path.resolve(), f'Reuse target changed: {dest}')
        else:
            dest.symlink_to(source_path.resolve())
    report(RUN/'reuse.json', dict(prior=str(prior.relative_to(PROJECT)), **recorded,
           config_sha256=sha(config_path), links=len(paths), verified_pts_receipts=variants,
           next_group_min_index=contract['next_group_min_index'], old_exits=contract['exits'],
           old_full_log_sha256=sha(prior/'full.log'), old_commit=(prior/'commit.txt').read_text().strip(),
           old_pilot_sha256=sha(prior/'pilot.json'), cpu_wall_s=perf_counter()-start))


def admit_first(config_path, contract_path):
    start = perf_counter()
    config, contract = read(config_path), read(contract_path)
    data, lookup, groups, pilot, all_ids = task_plan(config)
    ancestor, = selected('recovery', groups, pilot, all_ids)
    group = groups[ancestor]
    key = str(min(group.values()))
    require(key == str(contract['next_group_min_index']), 'Wrong recovered group')
    native = check_native(RUN/'rgb'/f'{key}.json', config_path, data, lookup, ancestor, group)
    original = next(v for v in native['videos'] if v['role'] == 'real')
    stream = contract['stream']
    require(original['source_sha256'] == contract['source_sha256']
            and original['frame_count'] == int(stream['nb_frames'])
            and original['time_base'] == stream['time_base']
            and original['source_rate'] == stream['avg_frame_rate']
            and all(original['geometry'][k] == stream[k] for k in ('width','height')),
            'Recovered true media differs from interruption receipt')
    for video in native['videos']:
        require(Fraction(video['duration']) > Fraction(video['relative_pts'][-1])
                and all(o['geometry'] == video['geometry'] and o['duration'] == video['duration']
                        and o['exact_grid_match'] for o in video['outputs'].values()),
                'First recovery group changed geometry, duration or grid mapping')
    require(abs(Fraction(original['duration']) - Fraction(stream['duration'])) <= Fraction(1, 1000000),
            'Recovered true media duration differs from interruption receipt')
    feature = check_feature(RUN/'features'/f'{key}.json', config_path, config, data, sorted(group.values()))
    endpoints = check_scores(RUN/'score-recovery', config_path, config, sorted(group.values()))
    report(RUN/'recovery-admission.json', dict(passed=True, config_sha256=sha(config_path),
           first_group_min_index=int(key), rgb_sha256=native['artifact_sha256'],
           feature_sha256=feature['artifact_sha256'], rows=3, endpoints=endpoints,
           encode_timeout_s=1200, native_variants=6, cpu_wall_s=perf_counter()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('reuse','admit-first'))
    parser.add_argument('config', type=Path)
    parser.add_argument('contract', type=Path)
    args = parser.parse_args()
    require(RUN.name == RECOVERY_RUN, 'Only the registered new run can write recovery receipts')
    (reuse if args.operation == 'reuse' else admit_first)(args.config, args.contract)
