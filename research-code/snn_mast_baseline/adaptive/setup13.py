"""Sealed run, configuration and common I/O for the December 28 experiment."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE / name) for name in ('event_a', 'event_control')]
from common import REPO, PROJECT, atomic, check, digest, free, lock_new, pin, read, sha, snapshot, write
from cache import id_hash, metadata

DOC = REPO / 'research/records/2026-12-28-snn-adaptive'
CONFIG = DOC / 'config.json'
CFG = read(CONFIG)
PREV = REPO / CFG['parent']['records']
RUNS = PROJECT / 'runs'
ROOT = RUNS / CFG['batch']
LOCK = PROJECT / CFG['train']['gpu_lock']
DATA = ROOT / 'data'
T = CFG['train']
SEEDS = CFG['seeds']
CELLS = tuple(CFG['cells'])
VIEWS = CFG['eval']['views']


def provenance():
    src = snapshot()
    for name, expected in CFG['parent']['files'].items():
        check(sha(PREV / name) == expected, 'parent file: ' + name)
    return dict(commit=src['commit'], archive_sha256=src['archive_sha256'],
                plan_sha256=sha(DOC/'PLAN.md'), config_sha256=sha(CONFIG), batch=CFG['batch'])


def mask():
    import torch
    return torch.arange(8)[:, None] >= torch.tensor(CFG['input']['first_valid'])[None]


def folder(seed, cell):
    check(seed in SEEDS and cell in CELLS, 'unregistered model')
    return ROOT / 'train' / f'seed{seed}' / cell


def tensor_sha(x):
    a = x.detach().cpu().contiguous().numpy()
    return digest(memoryview(a).cast('B'))
