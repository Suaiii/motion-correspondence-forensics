"""Two-phase training-side CPU rehearsal. No entry point for training or independent panels."""

import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import re
import resource
import shutil
import sys
from time import monotonic, process_time
import unittest
from zipfile import ZipFile

import numpy as np
import torch

from b11_admit import inspect_manifest
from b11_control import audit, canonical, construct
from b11_flow import require
from b11_inputs import batches_for, ledger_for, logits_for, metadata, open_training, read, sha
from b11_replay import replay
from b11_verify import verify_replay
import test_b11


SOURCE = Path(__file__).resolve().parent
RUN = SOURCE.parent


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    require(path.parent == RUN and not path.exists() and not path.is_symlink(), f'Output exists: {path.name}')
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_bytes(data)
    temp.replace(path)


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def csv_data(items):
    stream = io.StringIO()
    columns = sorted(items[0], key=lambda field: (field not in ('endpoint', 'method'), field))
    writer = csv.DictWriter(stream, columns, lineterminator='\n')
    writer.writeheader()
    writer.writerows(items)
    return stream.getvalue().encode()


def identity():
    manifest = read(SOURCE/'manifest.json')
    cfg = read(SOURCE/'B11_CONFIG.json')
    contract = read(SOURCE/'ROUND.json', cfg['release_sha256']['ROUND.json'])
    section = contract['B']
    draft = read(SOURCE/'B11_STAGE2B_DRAFT.json')
    require(Path.cwd() == Path(contract['project']) and SOURCE.name == 'src' and RUN.name == manifest['commit']
            and re.fullmatch('[a-f0-9]{40}', RUN.name) and RUN == Path.cwd()/cfg['run']/RUN.name
            and Path(cfg['run']) == Path(contract['run_root'])/section['output']
            and section['branch'] == cfg['branch'] == 'snn/optimization-b'
            and cfg['release'] == manifest['release'] == draft['release']
            and cfg['base'] == manifest['base'] == section['base'], 'Not the published B11 snapshot')
    require(not any([contract['training_allowed'], contract['independent_panel_allowed'], section['can_open_new_panel'],
                     cfg['gpu'], cfg['training_allowed'], cfg['read_new_panels'], draft['training_allowed'],
                     draft['independent_panel_allowed'], torch.cuda.is_initialized(), os.environ['CUDA_VISIBLE_DEVICES']])
            and section['gpu'] == 'forbidden' and contract['seeds'] == cfg['seed_order'] == [101, 103, 107]
            and contract['arms'] == cfg['arms'] == ['i1d1', 'i1d0'] and cfg['training_sources'] == ['H', 'W']
            and cfg['namespace'] == section['shuffle_namespace'] == 'b11-v1'
            and cfg['rank_weight'] == section['rank_weight'] == cfg['guard_weight'] == section['real_guard']['weight'] == .25
            and cfg['margin'] == section['real_guard']['margin'] == 0 and cfg['microbatch'] == 8
            and cfg['gradient_atol'] == 1e-10 and cfg['top_decile_count'] == 40 and cfg['temporal_window_steps'] == 19,
            'B11 CPU protocol mismatch')
    with ZipFile(RUN/'snapshot.zip') as archive:
        require(set(archive.namelist()) == set(manifest['files']) | {'manifest.json'} and
                archive.read('manifest.json') == (SOURCE/'manifest.json').read_bytes(), 'Snapshot manifest')
        for name, digest in manifest['files'].items():
            require(sha(SOURCE/name) == digest == sha256(archive.read(name)).hexdigest(), f'Snapshot: {name}')
    return cfg, contract, dict(branch=section['branch'], release=cfg['release'], base=cfg['base'], commit=RUN.name,
        snapshot_sha256=sha(RUN/'snapshot.zip'), manifest_sha256=sha(SOURCE/'manifest.json'),
        config_sha256=sha(SOURCE/'B11_CONFIG.json'), draft_sha256=sha(SOURCE/'B11_STAGE2B_DRAFT.json'),
        training_contract_sha256=sha(SOURCE/'training_contract.json'), round_sha256=sha(SOURCE/'ROUND.json'))


def synthetic():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_b11)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped, 'Synthetic checks failed')
    return dict(tests=result.testsRun, failures=0, fp64=test_b11.gradient_acceptance(),
                small_exhaustive=60, negative_flow=['empty', 'step_shortage', 'local_bottleneck'],
                negative_loss=['invalid_label', 'nonfinite', 'repeated_slot', 'wrong_role', 'out_of_range', 'replay_drift'],
                negative_admission=['old_panel', 'reserve', 'unauthorized', 'missing', 'overlap', 'format', 'lineage'],
                synthetic_admission_rejections=19)


class Phase:
    def __init__(self, cfg):
        self.limit = cfg['minimum_free_bytes'] + cfg['output_allowance_bytes']
        self.start = monotonic()
        self.cpu = process_time()
        self.free = []
        self.mark('start')

    def mark(self, tag):
        self.free.append(shutil.disk_usage(RUN).free)
        require(self.free[-1] >= self.limit, 'Disk expansion required; stop and notify user')
        print(now(), tag, f'{monotonic()-self.start:.3f}s', self.free[-1], flush=True)

    def report(self):
        return dict(finished=now(), wall_seconds=monotonic()-self.start, cpu_seconds=process_time()-self.cpu,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    min_free_bytes=min(self.free), gpu_wait_seconds=0, gpu_peak_bytes=0)


def controls(src, cfg, phase, expected=None):
    schedules, plans, hashes, records = {}, {}, {}, {}
    for seed, source in product(cfg['seed_order'], cfg['training_sources']):
        key = f'{seed}-{source}'
        schedule_data = schedules[key] = batches_for(src, seed, source)
        for arm in cfg['arms']:
            name = f'{key}-{arm}'
            counts, selections = ledger_for(src, schedule_data, name)
            path = RUN/f'control-{name}.json'
            if expected is None and not path.exists():
                plan = construct(seed, source, arm, schedule_data, counts, selections)
                save(path, canonical(plan))
            plan = read(path, expected[name] if expected is not None else None)
            facts = audit(seed, source, arm, schedule_data, counts, selections, plan)
            hashes[name] = sha(path)
            records[name] = facts
            plans[name] = plan
            phase.mark(f"{name} flow={facts['flow']} deficit={facts['deficit']}")
        require(plans[key+'-i1d1']['receivers'] == plans[key+'-i1d0']['receivers'], 'Arms changed mapping')
    return schedules, plans, hashes, records


def seal_all(src, cfg, stamp, phase, tests):
    schedules, plans, hashes, records = controls(src, cfg, phase)
    summary = dict(identity=stamp, phase='all_assignments_sealed', sealed_utc=now(), plans=hashes,
                   flows=records, synthetic=tests, before_scores=True, resources=phase.report())
    path = RUN/'assignments.seal'
    save(path, encoded(summary))
    print('SEALED', sha(path), 'feasible', sum(item['feasible'] for item in records.values()), flush=True)


def playback(src, cfg, stamp, phase, seal_sha, verify):
    seal = read(RUN/'assignments.seal', seal_sha)
    completed = read(RUN/'seal.exit.json')
    require(seal['identity'] == stamp and seal['before_scores'] is True and completed['exit_code'] == 0
            and completed['result_sha256'] == seal_sha and completed['commit'] == stamp['commit'],
            'Sealing run not accepted')
    schedules, plans, hashes, records = controls(src, cfg, phase, seal['plans'])
    require(seal['plans'] == hashes and seal['flows'] == records, 'Assignment witness mismatch')
    phase.mark('sealed assignment check passed; opening training scores')
    train = open_training(src, plans, schedules, seal)
    checks, errors, private = Counter(), Counter(), {}
    tables = {'FLOW': [], 'COUNTS': [], 'REPLAY': []}
    inactive, infeasible = [], []
    for name, plan in plans.items():
        schedule_data = schedules[name.rsplit('-', 1)[0]]
        values = logits_for(src, name, train[name], schedule_data)
        path = RUN/f'replay-{name}.json'
        if verify or path.exists():
            item = read(path)
            require(item['seal'] == seal_sha and item['endpoint'] == name, 'Replay checkpoint')
            result = item['result']
            if verify:
                require(replay(src['ids'], values, schedule_data, plan) == result, 'Replay recomputation')
        else:
            result = replay(src['ids'], values, schedule_data, plan)
        independent = verify_replay(src['ids'], values, schedule_data, plan, result)
        if not verify and not path.exists():
            save(path, canonical(dict(seal=seal_sha, endpoint=name, result=result)))
        private[name] = sha(path)
        checks.update(result['checks'])
        checks.update(exact=independent['exact'], statistics=independent['statistics'])
        for field, value in dict(**result['max_errors'], scalar=independent['max_absolute_error']).items():
            errors[field] = max(errors[field], value)
        if not records[name]['feasible']:
            infeasible.append(name)
        if not result['replay']['hard@D']['G_active_slots']:
            inactive.append(name)
        tables['FLOW'].append(dict(endpoint=name, **records[name]))
        for key, kind in [('COUNTS', 'history'), ('REPLAY', 'replay')]:
            for method in (['hard_B9', 'random_B9', 'M_target'] if key == 'COUNTS' else cfg['replay']):
                if method in result[kind]:
                    tables[key].append(dict(endpoint=name, method=method, **result[kind][method]))
        phase.mark('verified ' + name)
    require(not torch.cuda.is_initialized() and checks['batches'] == 612 * (36 - len(infeasible)), 'Replay budget')
    outputs = {f'B11_{key}.csv': csv_data(items) for key, items in tables.items()}
    summary = dict(**stamp, run=str(RUN.relative_to(Path.cwd())), assignment_sha256=seal_sha,
        assignment_time=seal['sealed_utc'], plan_sha256=hashes, replay_sha256=private,
        synthetic=seal['synthetic'], checks=dict(checks), maximum_errors=dict(errors),
        export_sha256={name: sha256(data).hexdigest() for name, data in outputs.items()},
        inputs=dict(b10=sha(SOURCE/'B10_RECEIPT.json'), b10_training={key: src['old']['cloud_sha256'][key]
                    for key in ('training.json', 'training.npz')}, b9=src['refs']['b9_receipt'],
                    b6_inputs=src['refs']['b6_inputs'], b6_train=src['old']['audit']['O_train_npz'],
                    b4_views=src['views_sha256'], b4_receipt=src['refs']['weights'],
                    real_ids=src['old']['audit']['train_real_sha256'], schedules=src['old']['audit']['schedules']),
        audit=dict(endpoints=len(plans), checked_real_slots=19280*len(plans), checked_steps=612*len(plans),
                   hard_positive=12, strata_histograms=24, table_budget=1224, visits_per_schedule=38560),
        outcome=dict(software_pass=True, feasible_M=12-len(infeasible), infeasible=infeasible, inactive_G=inactive,
                     independent_materials=False, material_gate=inspect_manifest(None), launch=False),
        gpu=False, training=False, parameter_updates=0, development_predictions=False, independent_opened=False,
        python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__), exit_code=0)
    receipt = RUN/'B11_RECEIPT.json'
    if verify:
        previous = read(receipt)
        require(all(previous[key] == value for key, value in summary.items()), 'Receipt mismatch')
        require(all((RUN/name).read_bytes() == data for name, data in outputs.items()), 'CSV mismatch')
    else:
        for name, data in outputs.items():
            if (RUN/name).exists():
                require((RUN/name).read_bytes() == data, 'Partial export mismatch')
            else:
                save(RUN/name, data)
        save(receipt, encoded(dict(**summary, resources=dict(seal=seal['resources'], playback=phase.report()))))
    print('B11_RECEIPT', sha(receipt), 'checks', dict(checks), 'errors', dict(errors), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('seal', 'replay', 'verify'))
    parser.add_argument('--seal-sha256')
    args = parser.parse_args()
    require((args.phase == 'seal' and args.seal_sha256 is None) or (args.phase != 'seal' and
            re.fullmatch('[0-9a-f]{64}', args.seal_sha256 or '')), 'Replay requires the explicit sealed SHA')
    torch.set_num_threads(1)
    cfg, contract, stamp = identity()
    phase = Phase(cfg)
    with (RUN/'snapshot.zip').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        exit_path = RUN/(args.phase + '.exit.json')
        if args.phase == 'verify':
            completed = read(RUN/'replay.exit.json')
            require(completed['exit_code'] == 0 and completed['result_sha256'] == sha(RUN/'B11_RECEIPT.json'),
                    'No completed run')
            playback(metadata(SOURCE, contract), cfg, stamp, phase, args.seal_sha256, True)
            print('VERIFY_OK', phase.report(), flush=True)
            return
        require(not exit_path.exists(), 'Attempt ended; use verify or a new code SHA')
        try:
            if args.phase == 'seal':
                tests = synthetic()
                seal_all(metadata(SOURCE, contract), cfg, stamp, phase, tests)
                output = RUN/'assignments.seal'
            else:
                playback(metadata(SOURCE, contract), cfg, stamp, phase, args.seal_sha256, False)
                output = RUN/'B11_RECEIPT.json'
        except Exception as error:
            save(exit_path, encoded(dict(**stamp, exit_code=1, error=str(error), resources=phase.report())))
            raise
        save(exit_path, encoded(dict(**stamp, exit_code=0, result_sha256=sha(output), resources=phase.report())))


if __name__ == '__main__':
    main()
