"""R-016 P0.8 development-only input contract and experiment entry point."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

import torch

from audit_r016_cache_alignment import load, role, stats
from run import digest


def write_json(path, payload):
    tmp = path.with_suffix('.tmp')
    with tmp.open('x') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')
    tmp.replace(path)


def identity(row):
    return tuple(row[k] for k in ('sample_id', 'ancestor_id', 'split', 'label', 'generator',
                                  'real_source', 'condition', 'expected_sha256'))


def inputs(config):
    views = {}
    for name, item in config['views'].items():
        path = Path(item['path'])
        if digest(path) != item['sha256']:
            raise ValueError(f'Unexpected cache bytes: {path}')
        data = load(path)
        cohort = stats(data['rows'], expected_native=True)
        split_counts = dict(Counter(r['split'] for r in data['rows']))
        if (cohort['split_ancestors'] != config['ancestors'] or split_counts != config['rows'] or
                data['source']['ordered_sample_id_sha256'] != cohort['ordered_sample_id_sha256'] or
                bool(data['source'].get('exact_grid', False)) != (name == 'exact') or
                any(r['condition'] != 'original' for r in data['rows'])):
            raise ValueError(f'Unexpected cohort or cache contract: {path}')
        views[name] = data
    exact, prior = views['exact'], views['prior']
    if {identity(r) for r in exact['rows']} != {identity(r) for r in prior['rows']}:
        raise ValueError('Input sample identity mismatch between views')
    gate = json.loads((Path(config['views']['exact']['path']).parent.parent / 'p0_admission.json').read_text())
    if gate['shortcut_pass'] is not False or gate['cache_sha256'] != config['views']['exact']['sha256']:
        raise ValueError('Unexpected P0.7 admission state or cache')
    return exact, prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('benchmark', 'curves', 'summarize', 'localize', 'backend-smoke'))
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('commit')
    parser.add_argument('--atan-backward', choices=('torch', 'triton'), default='torch')
    args = parser.parse_args()
    from model import validate_atan_backward
    validate_atan_backward(args.atan_backward, 'cuda')
    if args.atan_backward != 'torch' and args.stage not in ('curves', 'localize', 'backend-smoke'):
        parser.error('--atan-backward triton is for training stages')
    torch.set_num_threads(2)
    config = json.loads(args.config.read_text())
    provenance = dict(atan_backward=args.atan_backward, code_commit=args.commit, config_sha256=digest(args.config), stage=args.stage,
                      mode='P0.8 development only', formal_admission=False,
                      torch_version=str(torch.__version__))
    with Path(config['gpu_lock']).open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        exact, prior = inputs(config)
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / f'{args.stage}_preflight.json', {
            **provenance, 'views':config['views'], 'ancestors':config['ancestors'], 'rows':config['rows'],
            'roles':dict(Counter(f"{r['split']}:{role(r)}" for r in exact['rows']))})
        if args.stage == 'backend-smoke':
            from p08_learning import trajectory
            if config['seeds'] != [17] or config['arms'] != ['i1d1'] or config['checkpoints'] != [8]:
                raise ValueError('Backend smoke requires the registered seed, arm and 8 updates')
            trajectory(config, exact, prior, args.output, 17, 'i1d1', False, provenance)
        elif args.stage == 'benchmark':
            from p08_throughput import benchmark
            benchmark(config, exact, args.output, provenance)
        else:
            from p08_learning import execute
            execute(args.stage, config, exact, prior, args.output, provenance)


if __name__ == '__main__':
    main()
