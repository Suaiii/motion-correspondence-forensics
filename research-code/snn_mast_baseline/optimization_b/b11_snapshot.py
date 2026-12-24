"""Deterministic Git snapshot of the approved training-only B11 contracts and code."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


CODE = 'research-code/snn_mast_baseline/optimization_b'
BATCH = 'research/records/2026-12-04-snn-propagation'
DOCS = BATCH + '/optimization-b'


def git(*args):
    return subprocess.check_output(['git', *args])


def blob(commit, path, digest=None):
    data = git('show', f'{commit}:{path}')
    if digest is not None and sha256(data).hexdigest() != digest:
        raise ValueError(path)
    return data


def subset(data, keys):
    return {key: data[key] for key in keys}


def snapshot(commit):
    commit = git('rev-parse', '--verify', commit + '^{commit}').decode().strip()
    files = {name: blob(commit, DOCS + '/' + name) for name in
             ('B11_CONFIG.json', 'B11_STAGE2B_DRAFT.json', 'PREREGISTRATION_B11_20261223.md')}
    cfg = json.loads(files['B11_CONFIG.json'])
    release, base = cfg['release'], cfg['base']
    for parent, tip in [(release, 'origin/master'), (base, commit), (commit, 'origin/' + cfg['branch'])]:
        git('merge-base', '--is-ancestor', parent, tip)
    paths = {'REVIEW_20261223.md': BATCH + '/joint-ab/ar6-b10/REVIEW_20261223.md',
             'SOURCE_REVIEW.md': 'research/records/2026-12-21-transfer-controls/source/README.md',
             'NEXT_RESEARCH_PLAN_20261222.md': BATCH + '/NEXT_RESEARCH_PLAN_20261222.md'}
    for name, digest in cfg['release_sha256'].items():
        files[name] = blob(release, paths.get(name, cfg['round_path'] + '/' + name), digest)
    contract = json.loads(files['ROUND.json'])
    if git('rev-parse', release + '^').decode().strip() != contract['control_parent'] or contract['B']['base'] != base:
        raise ValueError('Release ancestry')
    inputs = contract['inputs']
    history = {}
    for key in ('previous', 'read_only', 'reference'):
        location = BATCH + '/joint-ab/' + inputs[key].removeprefix('../')
        history[key] = json.loads(blob(release, location, inputs[key + '_sha256']))
    files['B10_RECEIPT.json'] = blob(base, BATCH + '/' + contract['B']['receipt'], contract['B']['receipt_sha256'])
    b6 = json.loads(blob(base, DOCS + '/B6_RECEIPT.json', cfg['base_sha256']['B6_RECEIPT.json']))
    b9 = json.loads(blob(base, DOCS + '/B9_RECEIPT_20261221.json', cfg['base_sha256']['B9_RECEIPT_20261221.json']))
    refs = history['reference']
    training = dict(
        paths=subset(history['read_only']['read_only'], ('input_run', 'b4_archive', 'b4_receipt_sha256', 'b4_config_sha256')),
        weights=refs['B4_receipt'],
        endpoints={name: subset(item, ('order', 'lr', 'initial_sha256', 'checkpoint_sha256', 'receipt_sha256'))
                   for name, item in refs['endpoints'].items()},
        b6_analysis=history['previous']['B']['train_O_analysis_sha256'], b6_inputs=b6['cloud_sha256']['inputs.json'],
        b6_rows={name: b6['models'][name]['train_sha256'] for name in refs['endpoints']},
        b9=subset(b9, ('run', 'commit', 'config_sha256')), b9_receipt=b9['independent_verification']['receipt_sha256'])
    files['training_contract.json'] = json.dumps(training, sort_keys=True).encode()
    for name in ('b9_loss.py', 'b10_selection.py', 'b10_stats.py'):
        files[name] = blob(base, CODE + '/' + name, cfg['base_sha256'].get(name))
    for path in git('ls-tree', '-r', '--name-only', commit, CODE).decode().splitlines():
        name = Path(path).name
        if name.endswith('.py') and name.startswith(('b11_', 'test_b11')):
            files[name] = blob(commit, path)
    manifest = dict(commit=commit, release=release, base=base,
                    files={name: sha256(data).hexdigest() for name, data in files.items()})
    files['manifest.json'] = json.dumps(manifest, sort_keys=True).encode()
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


if __name__ == '__main__':
    sys.stdout.buffer.write(snapshot(sys.argv[1]))
