"""Validate A-R1 artifact coverage, seals and resource receipts."""
import argparse
from datetime import datetime
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from ar1_panel import ARMS, VIEWS, array_sha, load_panel
from ar1_run import RUN, verify_shard
from core import PROJECT, ROLES, read, report, require, sha


def collect(config_path, *, running=False):
    start = perf_counter()
    config = read(config_path)
    data, _, panels, pilot = load_panel(config)
    groups = panels['993']['groups']
    expected = {str(min(group.values())): ancestor for ancestor, group in groups.items()}
    union = panels['993']['indices']
    digest = sha(config_path)
    gate = read(RUN/'pilot.json')
    require(gate['pass'] and gate['config_sha256'] == digest and gate['groups'] == len(pilot),
            'Missing frozen pilot admission')

    def seals(folder, wanted):
        directory = RUN/folder
        found = {f.stem for f in directory.glob('*.json')}
        require(found <= set(wanted) and (running or found == set(wanted)),
                f'Wrong {folder} receipt coverage')
        return {key:verify_shard(directory/f'{key}.json', directory/f'{key}.npz', config_path)
                for key in sorted(found)}

    native = seals('rgb', expected)
    features = seals('features', expected)
    require(set(features) <= set(native), 'Feature shard without native seal')
    videos = []
    scratch = []
    for key, receipt in native.items():
        ancestor = expected[key]
        records = receipt['videos']
        indices = sorted(groups[ancestor].values())
        require(receipt['ancestor'] == ancestor and len(records) == 3
                and {row['role'] for row in records} == set(ROLES), 'Wrong native triplet')
        for row, idx in zip(records, indices, strict=True):
            original = data['rows'][idx]
            require(all(row[k] == original[k] for k in ('sample_id','ancestor_id','source_video_id'))
                    and row['source_sha256'] == original['expected_sha256']
                    and set(row['outputs']) == {'23','32'}
                    and all(o['relative_pts_match'] and o['frame_count'] == row['frame_count']
                            for o in row['outputs'].values()), 'Native identity or alignment failure')
        videos.extend(records)
        scratch.append(sum(x['temp_peak_bytes'] for x in records))
    for key, receipt in features.items():
        require(receipt['cache_max_difference'] <= config['feature_replay_tolerance'],
                'Clean re-extraction exceeds tolerance')
        with np.load(RUN/'features'/f'{key}.npz', allow_pickle=False) as f:
            require(f['indices'].tolist() == sorted(groups[expected[key]].values())
                    and f['residual'].shape == (3,3,8,7,14,14), 'Feature axes or rows changed')

    score_stats = {}
    for folder, seeds in (('score-full',config['seeds']),('diagnostic-scores',config['diagnostic_seeds'])):
        records = seals(folder, {f'{seed}-{arm}' for seed in seeds for arm in ARMS})
        for key, item in records.items():
            require(key == f"{item['seed']}-{item['arm']}" and item['rows'] == len(union)
                    and item['indices_le_i64'] == array_sha(union) and tuple(item['views']) == VIEWS
                    and item['zero_threshold_flips']
                    and item['max_clean_replay'] <= config['replay_tolerance'],
                    'Score receipt identity or clean replay')
            if folder == 'diagnostic-scores':
                require(item['max_hook_replay'] <= config['replay_tolerance'], 'Diagnostic replay differs')
                with np.load(RUN/folder/f'{key}.npz', allow_pickle=False) as f:
                    require(np.array_equal(f['indices'], union) and f['operator_view_rms'].shape ==
                            (len(union),3,7), 'Diagnostic rows or operators missing')
        score_stats[folder] = dict(endpoints=len(records),
            gpu_service_s=sum(x['gpu_service_s'] for x in records.values()),
            setup_and_io_s=sum(x['setup_and_io_s'] for x in records.values()),
            peak_allocated_bytes=max((x['peak_allocated_bytes'] for x in records.values()),default=0),
            min_free_bytes=min((x['free_bytes'] for x in records.values()),default=None))

    outputs, exits = {}, {}
    for name in ('pilot.exit','full.exit','diagnostic-control/exit','independent-operating/exit'):
        f = RUN/name
        if running and not f.exists():
            continue
        exits[name] = f.read_text().strip()
        require(exits[name].split()[-1] == '0', f'{name} failed')
    for name in ('diagnostic-control/operating-points.json','diagnostic-control/layers-and-support.json',
                 'independent-operating/result.json'):
        f = RUN/name
        if running and not f.exists():
            continue
        item = read(f)
        require(item['config_sha256'] == digest and set(item['panels']) == {'989','993'},
                f'{name} summary identity')
        outputs[name] = dict(sha256=sha(f), cpu_wall_s=item['cpu_wall_s'])
    if not running:
        independent = read(RUN/'independent-operating/result.json')
        require(independent['summary_sha256'] == outputs['diagnostic-control/operating-points.json']['sha256']
                and all(p['max_difference'] < 1e-12 for p in independent['panels'].values()),
                'Independent operating-point output does not verify the science summary')

    original_run = PROJECT/config['run']
    feature_timing = [read(f) for f in dict.fromkeys((
        original_run/'features-pilot.json', RUN/'features-pilot.json', *RUN.glob('features-full-*.json'),
    ))]
    if not running:
        require(sum(read(f)['groups'] for f in RUN.glob('features-full-*.json')) == len(groups)-len(pilot),
                'Full feature timing does not cover the admitted union')
    waits = {}
    for name in ('pilot.log','full.log','diagnostic-control/launcher.log'):
        waits[name] = sum(map(float,re.findall(r'\bwait_s ([0-9.]+)',(RUN/name).read_text())))
    return dict(observed_at=datetime.now().astimezone().isoformat(), run=str(RUN.relative_to(PROJECT)),
        originally_registered_run=config['run'], config_sha256=digest, verified_native_groups=len(native),
        verified_native_variants=2*len(videos), verified_feature_groups=len(features),
        scores=score_stats, waits_seconds=waits,
        feature_gpu_service_s=sum(x['gpu_service_s'] for x in feature_timing),
        feature_setup_and_io_s=sum(x['setup_and_io_s'] for x in feature_timing),
        feature_peak_allocated_bytes=max(x['peak_allocated_bytes'] for x in feature_timing),
        native_full_cpu_wall_s=read(RUN/'native-full.json')['cpu_wall_s'] if (RUN/'native-full.json').exists() else None,
        summed_native_encode_service_s=sum(o['encode_s'] for row in videos for o in row['outputs'].values()),
        summed_media_hash_io_s=sum(row['sha_io_s'] for row in videos),
        concurrent_scratch_upper_bound_bytes=max(scratch,default=0),
        commits={label:(RUN/folder/'commit.txt').read_text().strip()
                 for label,folder in (('execution',''),('diagnostics','diagnostic-control'),
                                      ('independent_operating','independent-operating'))},
        exits=exits, outputs=outputs, receipt_audit_cpu_s=perf_counter()-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--allow-running',action='store_true')
    args = parser.parse_args()
    report(args.output, collect(args.config, running=args.allow_running))
