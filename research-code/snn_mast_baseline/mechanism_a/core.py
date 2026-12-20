"""Shared A-only storage and deterministic post-prefix permutation contract."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

PROJECT = Path('/root/autodl-tmp/cvpr27')
ROOT = PROJECT / 'runs/snn_ab_20261213_v1'
SUMMARY = PROJECT / 'runs/r016_overnight_assay_20261213_v1/clean-summary.json'
CACHE = PROJECT / 'runs/r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
HELPER = ROOT / 'tools/snn_ab_shared.py'
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
PATHS = ('O', 'R', 'H', 'J')
PATTERNS = tuple(itertools.islice(itertools.permutations(range(2, 8)), 1, None))


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:
        state=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024), b''):
            state.update(block)
        return state.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, write):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'wb') as f:
            write(f)
            f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def report(path, value):
    atomic(path, lambda f: f.write((json.dumps(value, indent=2, allow_nan=False)+'\n').encode()))


def order_for(identity, salt, n):
    # SHA-ranked lexicographic nonidentity candidates, no RNG-version dependence.
    key = (salt+'\0'+identity+'\0').encode()
    return [(0, 1, *p) for p in sorted(PATTERNS, key=lambda p: (hashlib.sha256(key+bytes(p)).digest(), p))[:n]]


def role(row):
    return row.get('archive_role') or row.get('generator') or 'real'
