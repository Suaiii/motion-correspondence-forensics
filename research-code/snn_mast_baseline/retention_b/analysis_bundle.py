"""Package the CPU evaluator separately; do not alter the live training snapshot."""

from hashlib import sha256
from io import BytesIO
import json
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from bundle import CODE, git


def package(revision):
    training = 'f0678ffcdd1d157044202b0a32094844af532ec5'
    commit = git('rev-parse', '--verify', revision + '^{commit}').decode().strip()
    git('merge-base', '--is-ancestor', training, commit)
    members = {name:git('show', f'{commit}:{CODE}/retention_b/{name}')
               for name in ['screen.py', 'recheck.py', 'audit_run.py', 'test_screen.py']}
    manifest = dict(commit=commit, training=training,
                    files={name:sha256(data).hexdigest() for name, data in members.items()})
    members['analysis-manifest.json'] = json.dumps(manifest, sort_keys=True).encode()
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name, data in sorted(members.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


if __name__ == '__main__':
    sys.stdout.buffer.write(package(sys.argv[1]))
