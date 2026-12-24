"""Run or independently verify B10 in its commit-specific directory under the B10 root."""

import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import resource
import shutil
import sys
from time import monotonic, process_time
from zipfile import ZipFile

import numpy as np

from b10_export import reports
from b10_inputs import cohorts, inspect, panel_scores, read, sha, sources
from b10_stats import gates, panel_results, require, weights
from b10_verify import verify


SNAPSHOT = Path(__file__).resolve().parent
RUN = SNAPSHOT.parent


def encoded(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def save(path, payload):
    temp = path.with_suffix(path.suffix + '.partial')
    with temp.open('wb') as stream:
        if isinstance(payload, dict):
            np.savez_compressed(stream, **payload)
        else:
            stream.write(payload)
    temp.replace(path)


def envelope():
    cfg = read(SNAPSHOT/'B10_CONFIG.json')
    manifest = read(SNAPSHOT/'manifest.json')
    require(RUN == (Path(cfg['run'])/manifest['commit']).resolve() and SNAPSHOT.name == 'src'
            and RUN.parent.name == 'b10_tail_audit_v1' and len(manifest['commit']) == 40,
            'Wrong B10 path')
    with ZipFile(RUN/'snapshot.zip') as archive:
        for name, digest in manifest['files'].items():
            require(sha(SNAPSHOT/name) == digest == sha256(archive.read(name)).hexdigest(), f'Snapshot: {name}')
        require(archive.read('manifest.json') == (SNAPSHOT/'manifest.json').read_bytes(), 'Manifest mismatch')
    return cfg, dict(commit=manifest['commit'], release=cfg['release'], base=cfg['base'],
                     snapshot_sha256=sha(RUN/'snapshot.zip'), manifest_sha256=sha(SNAPSHOT/'manifest.json'),
                     config_sha256=sha(SNAPSHOT/'B10_CONFIG.json'), round_sha256=sha(SNAPSHOT/'ROUND.json'))


def check_space(cfg):
    available = shutil.disk_usage(RUN).free
    if available < cfg['minimum_free_bytes'] + cfg['output_allowance_bytes']:
        raise RuntimeError(f'B10 disk expansion required: {available} bytes free. Stop and notify user.')
    return available


def execute(verify_only, cfg, identity):
    import torch

    torch.set_num_threads(1)
    timings = {}
    free = [check_space(cfg)]
    def phase(label, start):
        free.append(check_space(cfg))
        timings[label] = monotonic() - start
        print(label, round(timings[label], 3), 's', 'available', free[-1], flush=True)
    began = monotonic()
    cpu_start = process_time()
    src = sources(SNAPSHOT)
    cohort = cohorts(src)
    phase('input', began)
    start = monotonic()
    scores, training_arrays, train_report = inspect(src, cohort)
    phase('endpoints', start)
    export = RUN/'export'
    if not verify_only:
        export.mkdir(exist_ok=True)
        save(RUN/'training.npz', training_arrays)
        save(RUN/'training.json', encoded(train_report))
    require(read(RUN/'training.json') == train_report, 'Training summary mismatch')
    with np.load(RUN/'training.npz', allow_pickle=False) as recorded:
        require(set(recorded.files) == set(training_arrays) and all(np.array_equal(value, recorded[key])
                for key, value in training_arrays.items()), 'Training arrays mismatch')
    bootstrap = src['contract']['bootstrap']
    rng = np.random.default_rng(bootstrap['seed'])
    panels, traces = {}, {}
    artifacts = ['training.json', 'training.npz']
    for size in src['contract']['panels_in_order']:
        start = monotonic()
        panel = str(size)
        result = RUN/f'panel-{panel}.json'
        detail = RUN/f'trace-{panel}.npz'
        seal = RUN/f'panel-{panel}.seal'
        if verify_only or seal.is_file():
            check = read(seal)
            require(check == dict(**identity, panel=sha(result), trace=sha(detail)), 'Panel seal')
            panels[panel] = read(result)
            with np.load(detail, allow_pickle=False) as data:
                require(np.array_equal(data['layout'], cohort['layouts'][panel]), 'Trace axes')
                traces[panel] = {key:data[key] for key in data.files if key != 'layout'}
            if not verify_only:
                for width in (size, 400, 3):
                    weights(rng, width, bootstrap['draws'])
        else:
            inputs = panel_scores(cohort, scores, panel)
            panels[panel], traces[panel] = panel_results(panel, inputs, rng, bootstrap['draws'])
            save(result, encoded(panels[panel]))
            save(detail, dict(layout=cohort['layouts'][panel], **traces[panel]))
            save(seal, encoded(dict(**identity, panel=sha(result), trace=sha(detail))))
        artifacts.extend([result.name, detail.name, seal.name])
        phase('panel_' + panel, start)
    decision = gates(panels)
    start = monotonic()
    verified = verify(src, train_report, training_arrays, panels, traces, decision)
    phase('independent', start)
    require(not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES'] == '', 'GPU visible or initialized')
    files = reports(panels, train_report)
    hashes = {name:sha256(data).hexdigest() for name, data in files.items()}
    evidence = {name:sha(RUN/name) for name in artifacts}
    shared = dict(**identity, decision=decision, verification=verified, export_sha256=hashes, cloud_sha256=evidence)
    receipt = export/'B10_RECEIPT.json'
    if verify_only:
        saved = read(receipt)
        require(all(saved[key] == value for key, value in shared.items()), 'Receipt disagreement')
        require(all(sha(export/name) == digest for name, digest in hashes.items()), 'CSV disagreement')
    else:
        for name, data in files.items():
            save(export/name, data)
        sources_used = dict(b4_receipt=src['prior']['b4_receipt_sha256'], b4_reference=sha(SNAPSHOT/'B4_D_REFERENCE.json'),
                            dense=src['prior']['dense_sha256'], indices=src['prior']['source_index'],
                            b6_analysis=src['contract']['B']['train_O_analysis_sha256'], b6_inputs=src['b6_sha'],
                            b9_commit=src['receipt']['commit'], b9_receipt=sha(src['b9']/'receipt.json'),
                            b9_analysis=src['receipt']['evidence_sha256']['analysis.json'])
        summary = {key:value for key, value in train_report.items() if key not in ('overlaps','selections')}
        report = dict(**shared, run=str(RUN.relative_to(Path.cwd())), inputs=sources_used, audit=summary,
                      endpoints=dict(D=12, random=12, hard=12, b4_files=36, random_tables=6,
                                     resume_step4=8, steps=612, visits=38560, extra_selections=1224),
                      gpu=False, wait_seconds=0, new_training=0, seconds=timings,
                      wall_seconds=monotonic()-began, cpu_seconds=process_time()-cpu_start,
                      free_bytes=free, min_free_bytes=min(free), python=sys.version.split()[0], numpy=np.__version__,
                      torch=str(torch.__version__), peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      completed_utc=datetime.now(timezone.utc).isoformat(), exit_code=0)
        save(receipt, encoded(report))
    print('verified', verified['total'], 'max_error', verified['max_abs_error'], 'receipt', sha(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    cfg, identity = envelope()
    if args.verify_only:
        execute(True, cfg, identity)
        return
    check_space(cfg)
    with (RUN/'audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (RUN/'exit.json').exists(), 'Attempt ended, use --verify-only for a completed audit')
        try:
            execute(False, cfg, identity)
        except Exception as error:
            save(RUN/'exit.json', encoded(dict(**identity, exit_code=1, error=str(error))))
            raise
        save(RUN/'exit.json', encoded(dict(**identity, exit_code=0, receipt=sha(RUN/'export/B10_RECEIPT.json'))))


if __name__ == '__main__':
    main()
