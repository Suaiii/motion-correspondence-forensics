"""Build a deterministic private CPU snapshot from the published Git objects, to stdout."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


CODE = 'research-code/snn_mast_baseline/optimization_b'
BATCH = 'research/records/2026-12-04-snn-propagation'
DOCUMENTS = BATCH + '/optimization-b'


def git(*args):
    return subprocess.check_output(['git', *args])


def snapshot(commit):
    config = git('show', f'{commit}:{DOCUMENTS}/B10_CONFIG.json')
    cfg = json.loads(config)
    base, release = cfg['base'], cfg['release']
    for parent, tip in ((release, 'origin/master'), (base, commit), (commit, 'origin/snn/optimization-b')):
        git('merge-base', '--is-ancestor', parent, tip)
    files = {'B10_CONFIG.json':config}
    for name, expected in cfg['release_sha256'].items():
        files[name] = git('show', f"{release}:{cfg['round_path']}/{name}")
        if sha256(files[name]).hexdigest() != expected:
            raise ValueError(name)
    for name in ('B6_RECEIPT.json', 'B9_RECEIPT_20261221.json'):
        files[name] = git('show', f'{base}:{DOCUMENTS}/{name}')
    for name, relative in [('B4_D_REFERENCE.json', 'ar5-b9/B4_D_REFERENCE.json'),
                           ('B9_ROUND.json', 'ar5-b9/ROUND.json'),
                           ('ROUND_TRANSFER_20261215.json', 'ROUND_TRANSFER_20261215.json')]:
        files[name] = git('show', f'{release}:{BATCH}/joint-ab/{relative}')
    note = 'PREREGISTRATION_B10_20261222.md'
    files[note] = git('show', f'{commit}:{DOCUMENTS}/{note}')
    for path in git('ls-tree', '-r', '--name-only', commit, CODE).decode().splitlines():
        name = Path(path).name
        if name.endswith('.py') and name.startswith(('b10_', 'test_b10')):
            files[name] = git('show', f'{commit}:{path}')
    manifest = dict(commit=git('rev-parse', commit).decode().strip(), release=release, base=base,
                    files={name:sha256(content).hexdigest() for name, content in files.items()})
    files['manifest.json'] = json.dumps(manifest, sort_keys=True).encode()
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name in sorted(files):
            archive.writestr(ZipInfo(name), files[name], compress_type=ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


if __name__ == '__main__':
    sys.stdout.buffer.write(snapshot(sys.argv[1]))
