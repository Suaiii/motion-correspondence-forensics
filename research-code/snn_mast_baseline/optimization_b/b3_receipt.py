"""Export the verified B3 result and compact provenance for the Git handoff."""

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def pack(root):
    cfg_path = root / 'research/records/2026-12-04-snn-propagation/optimization-b/B3_V2_CONFIG.json'
    cfg = read(cfg_path)
    cfg_sha = sha(cfg_path)
    result, checked, first = [read(root / name) for name in ('result.json', 'final-verified.json', 'first-verified.json')]
    commit = (root / 'commit').read_text().strip()
    if any(record['commit'] != commit or record['config_sha256'] != cfg_sha for record in (result, checked, first)):
        raise ValueError('Output belongs to a different training snapshot')
    if checked['result_sha256'] != sha(root / 'result.json') or result['cohort'] != first['cohorts'] or result['cohort'] != checked['cohorts']:
        raise ValueError('Independent analysis receipt differs from the evaluated result')
    if (root / 'continuation.exit').read_text().strip() != 'complete 0':
        raise ValueError('Continuation did not exit successfully')
    exits = {stage: read(root / f'{stage}.exit.json') for stage in ('prepare', 'encode', 'first', 'rest')}
    if any(status['exit_code'] != 0 for status in exits.values()):
        raise ValueError('At least one registered phase failed')
    cache = read(root / 'cache.json')
    files = ('prepared.json', 'feature-replay.json', 'cache.json', 'sources.sha256', 'original-bitrate.json',
             'first-pair.json', 'first-verified.json', 'rest.exit.json', 'result.json', 'final-verified.json',
             'continuation.exit', 'attempt-8b773eb/commit')
    inputs = {name: sha(root / name) for name in files}
    bitrate = read(root / 'original-bitrate.json')
    if inputs['original-bitrate.json'] != result['original_bitrate_sha256']:
        raise ValueError('Bitrate receipt differs from the evaluated input')
    snapshots = {}
    for directory, file in ((f'snapshot-{commit[:7]}', 'snapshot.tar'),
                            ('audit-ba20944', 'snapshot.tgz'), ('analysis-002418d', 'snapshot.tgz')):
        path = root / directory / file
        expected = (path.parent / 'snapshot.sha256').read_text().split()[0]
        if sha(path) != expected:
            raise ValueError(f'Snapshot digest mismatch: {directory}')
        commit_path = path.parent / 'commit'
        snapshot_commit = commit_path.read_text().strip() if commit_path.exists() else commit
        snapshots[directory] = dict(commit=snapshot_commit, sha256=expected)
    endpoints = checked['endpoints']
    if len(endpoints) != 6 or set(endpoints) != set(result['engineering']):
        raise ValueError('B3 requires all six new endpoints')
    for key, entry in endpoints.items():
        expected = result['engineering'][key]
        if (entry['receipt_sha256'], entry['old_scores_sha256']) != (
                expected['new_receipt_sha256'], expected['old_scores_sha256']):
            raise ValueError(f'Independent endpoint identity differs: {key}')
    statuses = [entry['endpoint'] for entry in endpoints.values()]
    waits = [entry['queue']['gpu_wait_seconds'] for entry in endpoints.values()]
    timing = {field: sum(status[field] for status in statuses)
              for field in ('source_and_cache_io_seconds', 'train_input_io_seconds', 'checkpoint_io_seconds',
                            'train_compute_seconds', 'evaluation_wall_seconds', 'gpu_service_wall_seconds')}
    timing.update(training_gpu_lock_wait_seconds=sum(waits), bitrate_cpu_seconds=bitrate['wall_seconds'],
                  preparation_cpu_seconds=exits['prepare']['wall_seconds'], feature_gpu_service_seconds=cache['service_wall_seconds'],
                  feature_gpu_lock_wait_seconds=exits['encode']['gpu_wait_seconds'], feature_io_seconds=cache['io_seconds'],
                  analysis_cpu_seconds=result['wall_seconds'])
    resources = dict(peak_gpu_allocated_bytes=max(cache['peak_gpu_bytes'], *(item['peak_gpu_bytes'] for item in statuses)),
                     minimum_recorded_free_bytes=min(cache['free_bytes'], checked['free_bytes'],
                                                     first['free_bytes'], *(item['free_bytes'] for item in statuses)))
    return dict(run=str(root), control_commit=cfg['control'], trainer_commit=cfg['trainer'], extractor_commit=cfg['extractor'],
                config_sha256=cfg_sha, snapshots=snapshots, cloud_sha256=inputs, queue=exits, cache=cache,
                feature_replay=read(root / 'feature-replay.json'), timing_seconds=timing, resources=resources,
                bitrate=dict(coverage=bitrate['coverage'], missing=len(bitrate['unavailable']), ffprobe=bitrate['ffprobe']),
                cohorts=result['cohort'], seeds=result['seeds'], bootstrap_draws=result['bootstrap_draws'],
                pass_gate=result['pass_gate'], gate=result['gate'], endpoints=endpoints,
                metrics=result['metrics'], bias=result['bias'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(pack(args.root), ensure_ascii=False, indent=2, allow_nan=False))
