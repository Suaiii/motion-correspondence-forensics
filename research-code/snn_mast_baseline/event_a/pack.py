#!/usr/bin/env python3
"""Build a single deployable script and an incremental Git bundle from committed files."""
from base64 import b64encode
import gzip
from pathlib import Path
import subprocess
import textwrap

from common import CFG, DOC, HERE, REPO, check, digest, sha

INSTALLER = '''#!/bin/bash
set -euo pipefail
exec "${EVENT_A_PYTHON:-/root/miniconda3/bin/python}" -B -u - "$@" <<'EVENT_A_PY'
import base64, fcntl, gzip, hashlib, io, os, shutil, sys, tarfile, tempfile
from pathlib import Path
revision = '@COMMIT@'
expected = '@ARCHIVE@'
root = Path('@ROOT@')
local = os.environ.get('EVENT_A_LOCAL_CHECK')
if local:
    if sys.argv[1:] != ['check']:
        raise SystemExit('Local deployment is restricted to the synthetic CPU check.')
    root = Path(local).resolve()
if not root.is_dir():
    raise SystemExit('Missing run root ' + str(root))
if shutil.disk_usage(root).free < 15 << 30 and sys.argv[1:] != ['status']:
    raise SystemExit('SPACE STOP | less than 15 GiB free. Notify owner.')
archive = gzip.decompress(base64.b64decode(b"""@PAYLOAD@"""))
if hashlib.sha256(archive).hexdigest()!=expected:
    raise SystemExit('Corrupt A package')
code = root / 'code_a'
code.mkdir(exist_ok=True)
dest = code / revision
with (code/'.install.lock').open('a+b') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not dest.exists():
        scratch = Path(tempfile.mkdtemp(prefix='.install-',dir=code))
        (scratch/'code.tar').write_bytes(archive)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for item in tar:
                if item.isdir():
                    continue
                path = Path(item.name)
                if not item.isfile() or path.is_absolute() or '..' in path.parts:
                    raise SystemExit('Unexpected package member')
                out = scratch / 'src' / path
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_bytes(tar.extractfile(item).read())
        scratch.rename(dest)
    if (dest/'code.tar').read_bytes()!=archive:
        raise SystemExit('Installed code conflicts with the supplied Git archive')
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for item in tar:
            if item.isfile() and (dest/'src'/item.name).read_bytes()!=tar.extractfile(item).read():
                raise SystemExit('Installed file changed: '+item.name)
launcher = dest / 'src/research-code/snn_mast_baseline/event_a/launch.py'
os.environ.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',EVENT_A_TEST_DIR=str(dest),
                  CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
os.execv(sys.executable,[sys.executable,'-B','-u',str(launcher),*sys.argv[1:]])
EVENT_A_PY
'''


def git(*args):
    return subprocess.check_output(['git',*args],cwd=REPO)


def main():
    rev = git('rev-parse','HEAD').decode().strip()
    reference = 'refs/heads/'+CFG['branch']
    check(git('rev-parse',reference).decode().strip()==rev, 'wrong release branch')
    check(not git('status','--porcelain','--',str(HERE),str(DOC)), 'commit A files first')
    check(sha(HERE.parent/'model.py')==CFG['model_sha256'],'shared model')
    files = [HERE.parent/'model.py',*sorted(HERE.glob('*.py')),DOC/'config.json',DOC/'PROTOCOL.md']
    archive = git('archive','--format=tar',rev,'--',*(p.relative_to(REPO).as_posix() for p in files))
    out = DOC / 'delivery' / rev
    out.mkdir(parents=True,exist_ok=True)
    package = out/'event-a.sh'
    text = INSTALLER.replace('@COMMIT@',rev).replace('@ARCHIVE@',digest(archive))
    text = text.replace('@ROOT@',str(Path(CFG['project'])/'runs'/CFG['run']))
    payload = '\n'.join(textwrap.wrap(b64encode(gzip.compress(archive,mtime=0)).decode(),100))
    text = text.replace('@PAYLOAD@',payload)
    if package.is_file():
        check(package.read_text()==text, 'existing package mismatch')
    else:
        package.write_text(text)
        package.chmod(0o755)
    bundle = out/'event-a.bundle'
    if not bundle.exists():
        git('bundle','create',str(bundle),CFG['parent']+'..'+reference)
    git('bundle','verify',str(bundle))
    check(git('bundle','list-heads',str(bundle)).decode().split()==[rev,reference], 'bundle ref')
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in (package,bundle)))
    print(out)
    print((out/'SHA256SUMS').read_text(),end='')


if __name__=='__main__':
    main()
