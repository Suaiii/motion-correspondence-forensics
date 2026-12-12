"""Run one admitted R-016 stage from its registered configuration."""

import argparse
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys

from run import digest


def require_admission(root, cache):
    report = json.loads((root / 'p0_admission.json').read_text())
    rebuilt = json.loads((root / 'fixed_audit' / 'summary.json').read_text())['fixed']
    if not (report['semantic_pass'] and report['shortcut_pass'] and rebuilt['sampled_rows'] == 70
            and not any(rebuilt['same_index_mismatches'].values())
            and report['cache_sha256'] == rebuilt['cache_sha256']['dense'] == digest(cache)):
        raise ValueError('P0 scientific admission has not passed for this exact dense cache')


def run_stage(args):
    config = json.loads(args.config.read_text())
    root = args.root
    cache = root / 'cache' / f"{config['density']}.pt"
    require_admission(root, cache)
    if args.stage == 'p2':
        p1 = json.loads((root / 'p1_summary.json').read_text())
        if p1['config_sha256'] != digest(args.config):
            raise ValueError('P1 summarization used a different registered configuration')
    code = Path(__file__).parent
    job = root / f'{args.stage}_job'
    with (job / 'config.sha256').open('x') as stream:
        stream.write(digest(args.config) + '\n')

    def invoke(command):
        print(shlex.join(map(str, command)), flush=True)
        subprocess.run(command, check=True)

    def train(output, arms, seed, repeats, options=()):
        expected = {name for arm in arms for name in (f'{arm}.json', f'{arm}.jsonl', f'{arm}.pt')}
        if output.is_dir():
            present = {path.name for path in output.iterdir()}
            if expected <= present:
                print(f'Preserving completed artifacts at {output}', flush=True)
                return
            raise ValueError(f'partial run needs inspection: {output}')
        invoke([sys.executable, '-u', code / 'train_temporal.py', cache, output,
                '--seed', str(seed), '--epochs', str(config['epochs']), '--max-updates',
                str(config['updates']), '--train-repeats-per-epoch', str(repeats),
                '--device', 'cuda', '--lr', str(config['lr']), '--scale', str(config['scale']),
                '--arms', *arms, *options])

    with args.gpu_lock.open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.stage == 'p1':
            for domain, (trained, _) in config['p1_domains'].items():
                options = ['--train-generator', trained] if trained else []
                if domain == 'same':
                    options += ['--order-seed', str(config['order_seed'])]
                repeats = config['repeats_per_epoch']['same' if trained is None else 'cross']
                for seed in config['p1_seeds']:
                    train(root / 'p1' / domain / f'seed{seed}', ['statistics', 'semantic'], seed, repeats, options)
        else:
            for name, spec in config['p2_arms'].items():
                options = ['--depth', str(spec['depth']), '--readout', spec['readout'],
                           '--order-seed', str(config['order_seed']), '--block-rates']
                if spec['bypass_transform']:
                    options += ['--bypass-transform']
                train(root / 'p2' / name, [spec['arm']], config['p2_seed'],
                      config['repeats_per_epoch']['same'], options)
    invoke([sys.executable, code / 'summarize_r016_cache_fix.py', args.config, root, args.stage,
            root / f'{args.stage}_summary.json'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=('p1', 'p2'))
    parser.add_argument('gpu_lock', type=Path)
    run_stage(parser.parse_args())


if __name__ == '__main__':
    main()
