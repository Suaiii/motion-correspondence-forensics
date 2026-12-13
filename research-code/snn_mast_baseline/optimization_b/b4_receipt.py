"""Export B4's verified aggregate evidence and per-seed development metrics."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

from readout import read_json, require, sha, write_json
import numpy as np


def stage_logs(root, prefix):
    return [call for path in sorted((root / 'logs').glob(f'{prefix}*.json'))
            for call in read_json(path)['invocations']]


def view_evidence(root, views):
    groups = defaultdict(list)
    for row in views['rows']:
        groups[row['split'], row['role']].append(row)
    summary = {}
    for (split, role), rows in sorted(groups.items()):
        values = {'rows': len(rows), 'minimum_native_square_edge': min(row['square_edge'] for row in rows)}
        for field in ('pixel_mae', 'pixel_max', 'feature_mae', 'feature_max'):
            values[field] = np.quantile([row[field] for row in rows], [0, .5, 1]).tolist()
        summary[f'{split}/{role}'] = values
    return dict(covered=views['covered'], strata=summary, short_sha256=views['sha256'],
                original_replay=read_json(root / 'chunks/0000/complete.json')['original_replay'])


def timings(root, models, prologue, result, check):
    records = [e for e in models.values()]
    calls = [call for e in records for call in e['invocations']]
    decode, extract, historical, assemble = (stage_logs(root, prefix) for prefix in
                                             ('prepare-', 'encode-', 'historical-', 'view-assemble'))
    encode_status = [read_json(path) for path in sorted((root / 'chunks').glob('*/complete.json'))]
    prepare_status = [read_json(path) for path in sorted((root / 'chunks').glob('*/prepared.json'))]
    require(encode_status and len(encode_status) == len(prepare_status), 'View timing receipts incomplete')
    wall = lambda values: sum(call['wall_seconds'] for call in values)
    wait = lambda values: sum(call['gpu_wait_seconds'] or 0 for call in values)
    return dict(seconds=dict(decode_wall=wall(decode), assemble_wall=wall(assemble),
                             extract_wall=wall(extract), extract_lock_wait=wait(extract),
                             extract_worker_service=sum(row['worker_seconds'] for row in encode_status),
                             historical_wall=wall(historical), historical_lock_wait=wait(historical),
                             training_wall=wall(calls), training_lock_wait=wait(calls),
                             training_worker_service=sum(e['service_seconds'] for e in records),
                             training_compute=sum(e['compute_seconds'] for e in records),
                             training_input_io=sum(e['input_io_seconds'] for e in records),
                             training_source_io=sum(e['source_io_seconds'] for e in records),
                             checkpoint_io=sum(e['checkpoint_io_seconds'] for e in records),
                             endpoint_evaluation=sum(e['evaluation_seconds'] for e in records),
                             first_verify=prologue['verify_seconds'],
                             first_remaining_service_estimate=prologue['estimated_remaining_service_seconds'],
                             evaluation=result['cpu_seconds'], independent_verification=check['cpu_seconds']),
                peak_gpu_bytes=max(e['peak_bytes'] for e in records + encode_status),
                minimum_sampled_free_bytes=min(e['free_bytes'] for e in records + encode_status + prepare_status),
                training_throughput_min_median_max=np.quantile([e['throughput'] for e in records], [0, .5, 1]).tolist())


def export(root, verify_path, output):
    require(read_json(root / 'queue-exit.json')['exit_code'] == 0, 'Queue incomplete')
    result, first, views = (read_json(root / name) for name in ('result.json', 'first-block.json', 'views.json'))
    check = read_json(verify_path)
    require(sha(root / 'result.json') == check['result_sha256'] and check['matrix_models'] == len(result['models']) == 112
            and check['panels'] == result['panel'] == first['panel']
            and sha(root / 'first-block.json') == result['first_block_sha256']
            and sha(root / 'views.json') == result['views_sha256'], 'Final evidence identity')
    require(sha(root / 'snapshot.tgz') == (root / 'snapshot.sha256').read_text().split()[0], 'Training snapshot digest')
    output.mkdir(parents=True, exist_ok=True)
    for panel, families in result['results'].items():
        file = output / f'B4_{panel}_PER_SEED.csv'
        with file.open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('family','condition','metric','seed','value'))
            for family, conditions in families.items():
                for condition, metrics in conditions.items():
                    for metric, stats in metrics.items():
                        for seed, value in zip(result['seeds'], stats['per_seed'], strict=True):
                            writer.writerow((family, condition, metric, seed, value))
    files = ('snapshot.tgz', 'dependencies.sha256', 'view-plan.json', 'views.json',
             'first-block.json', 'historical-i1d1.json', 'historical-i1d0.json', 'result.json', 'queue-exit.json')
    evidence = {name: sha(root / name) for name in files}
    point_stats = {panel: {family: {condition: {metric: dict(
        point=stats['point'], ci95=stats['ci95'],
        leave_one_seed_out_range=[min(stats['leave_one_seed_out']), max(stats['leave_one_seed_out'])])
        for metric, stats in metrics.items()} for condition, metrics in conditions.items()}
        for family, conditions in families.items()} for panel, families in result['results'].items()}
    write_json(output / 'B4_RECEIPT.json', dict(run=str(root), training_commit=result['commit'],
        config_sha256=result['config_sha256'], cloud_sha256=evidence,
        verify_sha256=sha(verify_path), verify=check, panel=result['panel'], seeds=result['seeds'],
        draws=result['draws'], gate=result['gate'], pass_gate=result['pass_gate'],
        models=result['models'], view_evidence=view_evidence(root, views),
        timing=timings(root, result['models'], first, result, check), aggregates=point_stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('verification', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.root, args.verification, args.output)
