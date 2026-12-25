"""Configuration, identity and atomic files. This module does not import PyTorch."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DOC = REPO / 'research/records/2026-12-25-snn-event-coding/a'
CONFIG = DOC / 'config.json'
CFG = json.loads(CONFIG.read_text())
PROJECT = Path(CFG['project'])
ROOT = PROJECT / 'runs' / CFG['run']
TRAIN = ROOT / 'train'
GPU_LOCK = PROJECT / CFG['gpu_lock']
BATCHES = [(seed, tuple(CFG[which])) for which in ('main','reference') for seed in CFG['seeds']]
CELLS = [(s, c) for s, cells in BATCHES for c in cells]


def check(condition, error):
    if not condition:
        raise ValueError(str(error))


def canonical(data):
    return (json.dumps(data, allow_nan=False, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':')) + '\n').encode('utf8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 << 20), b''):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def free(path, extra=0):
    left = shutil.disk_usage(path).free
    if left < (CFG['min_free_gib'] << 30) + extra:
        raise OSError(f'SPACE STOP | {left} bytes free, preserve 15 GiB plus {extra} bytes. Notify owner.')
    return left


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, writer):
    tmp = path.with_name('.' + path.name + '.partial')
    with tmp.open('wb') as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def write(path, obj):
    payload = canonical(obj)
    atomic(path, lambda f: f.write(payload))


def pin(path, obj):
    if path.is_file():
        check(read(path) == json.loads(canonical(obj)), f'identity conflict {path}')
    else:
        write(path, obj)


def log(path, **record):
    payload = canonical(dict(unix=time.time(), pid=os.getpid(), **record))
    with path.open('ab') as f:
        f.write(payload)
    print(payload.decode().strip(), flush=True)


def snapshot():
    """Production runs use an exact git archive and its full revision, never a live checkout."""
    code = REPO.parent
    archive = code / 'code.tar'
    check(re.fullmatch('[a-f0-9]{40}', code.name) and REPO.name == 'src', 'use the sealed installer')
    with tarfile.open(archive, 'r:') as f:
        check(f.pax_headers.get('comment') == code.name, 'archive commit')
        entries = {x.name for x in f if x.isfile()}
        files = {p.relative_to(REPO).as_posix() for p in REPO.rglob('*') if p.is_file()}
        check(entries == files and files, 'archive file set')
        for name in files:
            check(f.extractfile(name).read() == (REPO / name).read_bytes(), 'source mismatch ' + name)
    check(sha(HERE.parent/'model.py') == CFG['model_sha256'], 'shared model.py')
    check(len(CELLS) == len(set(CELLS)) == 24 and BATCHES[0] == (17, ('OD','OC','SD','SC','TD','TC')), 'queue')
    return dict(commit=code.name, archive_sha256=sha(archive), config_sha256=sha(CONFIG),
                preregistration=sha(DOC/'PROTOCOL.md'), plan_sha256=CFG['plan_sha256'],
                contract_sha256=CFG['contract_sha256'],integration_commit=CFG['integration_commit'])


def model_dir(seed, cell):
    check((seed,cell) in CELLS, 'unregistered model')
    return TRAIN / f'seed{seed}' / cell


def lock_new(path):
    file = path.open('a+b')
    try:
        fcntl.flock(file.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        file.close()
        raise
    return file


def receipt(path, identity, artifact, **fields):
    data = dict(identity=identity, file=artifact.name, sha256=sha(artifact), **fields)
    write(path, data)
    return data
