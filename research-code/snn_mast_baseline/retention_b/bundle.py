"""Pack a fixed Git revision and its unmodified training dependencies to stdout."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


CODE = 'research-code/snn_mast_baseline'
RECORDS = 'research/records/2026-12-24-snn-retention'
TRANSFER = 'research/records/2026-12-04-snn-propagation/joint-ab/ROUND_TRANSFER_20261215.json'
TRAINER = 'b93bc9c9f586c5c77b8130c71cd42936be39ec18'
FROZEN = ('audit_native_windows audit_r016_cache_alignment cache_native_pairs cache_real_calibration_cohort '
          'attribute_native_pairs compare_experts evaluate fast_multispike features model p08_followup '
          'p08_learning p08_overnight paired_head_auc run summarize_r016_cache_fix train_temporal').split()
OLD = ('audit_inputs b3_data b3_train b4_protocol b4_train b9_common b9_loss b10_stats b10_verify '
       'b10_selection b11_loss b11_verify content_screen coverage dev996 panels readout').split()


def git(*args):
    return subprocess.check_output(['git', *args])


def bundle(revision):
    commit = git('rev-parse', '--verify', revision + '^{commit}').decode().strip()
    files = {}

    def put(path, ref=commit):
        name = Path(path).name
        if name in files:
            raise ValueError(name)
        files[name] = git('show', f'{ref}:{path}')

    for name in ('b/config.json', 'b/PROTOCOL.md', 'PLAN.md'):
        put(f'{RECORDS}/{name}')
    put(TRANSFER)
    cfg = json.loads(files['config.json'])
    git('merge-base', '--is-ancestor', cfg['base'], commit)
    for name in FROZEN:
        put(f'{CODE}/{name}.py', TRAINER)
    for name in OLD:
        put(f'{CODE}/optimization_b/{name}.py', cfg['base'])
    for path in git('ls-tree', '-r', '--name-only', commit, CODE + '/retention_b').decode().splitlines():
        if path.endswith('.py'):
            put(path)
    metadata = dict(commit=commit, base=cfg['base'], trainer=TRAINER, frozen=FROZEN,
                    hashes={key: sha256(value).hexdigest() for key, value in files.items()})
    files['manifest.json'] = json.dumps(metadata, sort_keys=True).encode()
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for key, payload in sorted(files.items()):
            archive.writestr(ZipInfo(key), payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


if __name__ == '__main__':
    sys.stdout.buffer.write(bundle(sys.argv[1]))
