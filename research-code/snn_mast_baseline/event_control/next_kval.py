"""K400 validation: append-only cloud inventory and blinded admission for a separate real-only diagnostic."""
import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE = Path('/root/autodl-tmp/cvpr27')
HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'real.json').read_bytes())
RUN = BASE/'runs'/CFG['run']
SRC = BASE/'runs/snn_event_20261225_v1/data'
MEDIA = RUN/'media'


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def free():
    remaining = shutil.disk_usage(RUN).free
    need(remaining >= CFG['min_free_gib'] * 2**30, 'capacity stop')
    return remaining


def sha(b):
    return hashlib.sha256(b).hexdigest()


def lines(f):
    with f.open() as h:
        return [json.loads(x) for x in h]


def save(path, b):
    if path.exists():
        need(path.read_bytes() == b, 'existing file differs: '+str(path))
        return
    tmp = path.with_suffix('.partial')
    tmp.write_bytes(b)
    os.replace(tmp, path)


def records(name, rows):
    save(RUN/name, ''.join(json.dumps(x, sort_keys=True)+'\n' for x in rows).encode())


def fetch(part, size, url, allowed):
    dest = RUN/f'part_{part}.jsonl'
    if dest.exists():
        return lines(dest)
    for attempt in range(3):
        rows = []
        try:
            with urllib.request.urlopen(url, timeout=75) as f:
                need(int(f.headers['Content-Length']) == size, 'unexpected size')
                with tarfile.open(fileobj=f, mode='r|gz', bufsize=256*1024) as tar:
                    for m in tar:
                        if not m.isfile() or not m.name.lower().endswith('.mp4'):
                            continue
                        name = Path(m.name).name
                        match = re.fullmatch(r'([\w-]{11})_(\d+)_(\d+)\.mp4', name, re.ASCII)
                        need(match and m.size < 200*1024**2, 'unexpected member: '+name)
                        uid, start, end = match.groups()
                        free()
                        entry = dict(part=part, name=name, uid=uid, start=int(start), end=int(end))
                        if (uid, int(start), int(end)) not in allowed:
                            rows.append(dict(entry, reject='not_val_segment'))
                            continue
                        data = tar.extractfile(m).read()
                        need(len(data) == m.size, 'truncated video')
                        save(MEDIA/name, data)
                        rows.append(dict(entry, nbytes=len(data), sha256=sha(data), reject=''))
                        if len(rows) % 100 == 0:
                            print('received', part, len(rows), free(), flush=True)
            need(rows, 'missing video members')
            records(dest.name, rows)
            return rows
        except (OSError, EOFError, tarfile.TarError) as e:
            print('interrupted', part, attempt, type(e).__name__, flush=True)
            if attempt == 2:
                raise
            time.sleep(2)


def acquire():
    MEDIA.mkdir(parents=True, exist_ok=True)
    free()
    with urllib.request.urlopen(CFG['root']+'annotations/val.csv', timeout=30) as f:
        val = f.read()
    train = (BASE/'data/genvideo_n3_20261201/upstream/k400_train_annotations.csv').read_bytes()
    need(sha(val) == CFG['validation_sha256'] and sha(train) == CFG['train_sha256'], 'annotations')
    save(RUN/'val.csv', val)
    old = {r['youtube_id'] for r in csv.DictReader(io.StringIO(train.decode()))}
    kept = {(r['youtube_id'], int(r['time_start']), int(r['time_end']))
            for r in csv.DictReader(io.StringIO(val.decode()))
            if r['split'] == 'val' and r['youtube_id'] not in old}
    need(len(kept) == 19906 and len(old) == 246534, 'ID inventory')
    with urllib.request.urlopen(CFG['root']+'val/k400_val_path.txt', timeout=30) as f:
        urls = f.read().decode().split()
    with cf.ThreadPoolExecutor(4) as pool:
        jobs = []
        for i, size in zip(CFG['parts'], CFG['sizes'], strict=True):
            need(urls[i] == CFG['root']+f'val/part_{i}.tar.gz', 'part url')
            jobs.append(pool.submit(fetch, i, size, urls[i], kept))
        rows = [r for job in jobs for r in job.result()]
    records('inventory.jsonl', rows)
    print('inventory', len(rows), len({r['uid'] for r in rows}), sum(not r['reject'] for r in rows), free())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['acquire'])
    args = parser.parse_args()
    acquire()
