"""K400 validation: append-only cloud inventory and blinded admission for a separate real-only diagnostic."""
import argparse
from collections import Counter
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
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


def probe(path):
    from survey import inspect
    import av
    try:
        data = inspect(dict(path=str(path), expected_sha256=sha(path.read_bytes()),
                            sample_id='youtube:'+path.stem[:11], n3_index=-1))
    except av.error.FFmpegError as error:
        data = dict(reject='decode_'+type(error).__name__, expected_sha256=sha(path.read_bytes()))
    data.pop('seconds', None)
    return dict(data, name=path.name, uid=path.stem[:11], path=str(path))


def survey():
    # Idempotent technical checks can start on already closed files during transfer.
    folder = RUN/'inspect'
    folder.mkdir(exist_ok=True)
    with cf.ProcessPoolExecutor(4) as pool:
        files = sorted(p for p in MEDIA.glob('*.mp4') if not (folder/(p.stem+'.json')).is_file())
        for i, row in enumerate(pool.map(probe, files), 1):
            save(folder/(Path(row['name']).stem+'.json'), json.dumps(row).encode())
            if i % 128 == 0 or i == len(files):
                print('inspected', i, len(files), free(), flush=True)


def known_ids():
    past = BASE/'runs/r016_temporal_20261210'
    previous = dict(n2=past/'native_cohort_v1/result/windows.jsonl',
                    n3=BASE/'runs/r016_training_20261201/n3/manifest.jsonl',
                    openvidhd=past/'real_cal_openvid_manifest_v2/calibration_manifest.jsonl',
                    aigvdb=past/'real_cal_aigvdb_v1/calibration_manifest.jsonl',
                    dev=BASE/'data/dev_test/aigvdbench/RECEIPT.json')
    for group, path in previous.items():
        rows = lines(path) if group != 'dev' else json.loads(path.read_bytes())['files']
        found = {r['ancestor_id'][8:] for r in rows if str(r.get('ancestor_id')).startswith('youtube:')}
        found.update(r['source_video_id'] for r in rows if r.get('source_video_id'))
        need(found and all(len(x) == 11 for x in found), 'source field '+group)
        yield group, sha(path.read_bytes()), found
    for split in ['train', 'val', 'test']:
        path = BASE/f'data/video_evidence_expansion_20261008/sources/AIGVDBench/Split_{split}.jsonl'
        found = set()
        with path.open() as f:
            for r in map(json.loads, f):
                m = re.fullmatch(r'([\w-]{11})_\d+_\d+to\d+\.mp4', r['Video_id'], re.ASCII)
                if m:
                    found.add(m[1])
        need(found, 'AIGVDBench source IDs')
        yield 'official_'+split, sha(path.read_bytes()), found


def overlap(rows):
    hashes = {'pilot':'2df8da5582e8edaf68f167619cd0a8fc401cce834ec07ff6efa5a598fff55220',
              'full':'1efae58ec7d872a42146dfad77f4883cb9d9607a87230e42c9d38f31decd2ac6'}
    bank = []
    for k, d in hashes.items():
        path = SRC/f'survey/{k}.jsonl'
        need(sha(path.read_bytes()) == d, 'prior survey')
        bank.extend(x for x in lines(path) if not x['reject'])
    n_old = len(bank)
    bank.extend(rows)
    inp, out, binary = RUN/'hash-input', RUN/'parents', RUN/'phash-screen'
    with inp.open('w') as f:
        print(len(bank), file=f)
        for r in bank:
            print(*(v for pair in r['phash'] for v in pair), file=f)
        for r in bank:
            print(*r['rgb_sha256'], file=f)
    subprocess.run(['g++','-O3','-std=c++17','-o',binary,HERE/'phash_screen.cpp'],check=True)
    subprocess.run([binary,inp,out],check=True)
    roots = out.read_text().splitlines()[1:]
    need(len(roots) == len(bank), 'component count')
    counts = Counter(roots)
    return ({r['uid'] for r, c in zip(rows, roots[n_old:], strict=True) if counts[c] > 1},
            n_old, hashes)


def admit():
    free()
    survey()
    inventory = lines(RUN/'inventory.jsonl')
    names = {r['name'] for r in inventory if not r['reject']}
    need(names == {p.name for p in MEDIA.glob('*.mp4')}, 'member manifest')
    need(set(r['part'] for r in inventory) == set(CFG['parts']), 'shard coverage')
    count = Counter(x['uid'] for x in inventory)
    valid, rejected = [], Counter()
    for item in inventory:
        if item['reject']:
            rejected[item['reject']] += 1
            continue
        f = RUN/'inspect'/(Path(item['name']).stem+'.json')
        r = json.loads(f.read_bytes())
        need(r['uid'] == item['uid'] and r['name'] == item['name'] and
             r['expected_sha256'] == item['sha256'] == sha(Path(r['path']).read_bytes()), 'byte identity')
        if r['reject'] or count[item['uid']] != 1:
            rejected[r['reject'] or 'repeated_uid'] += 1
        else:
            need(len(set(r['pts'])) == len(set(r['ordinals'])) == 8, 'native timeline')
            valid.append(r)
    uids = {r['uid'] for r in valid}
    history, seen = {}, set()
    for name, digest, ids in known_ids():
        history[name] = dict(sha256=digest, n=len(ids), matches=len(uids & ids))
        seen.update(ids)
    hits, old_n, bank_hashes = overlap(valid)
    admitted = sorted([r for r in valid if r['uid'] not in hits | seen],
                      key=lambda x: sha((CFG['order']+x['uid']).encode()))
    size = CFG['reserve']+CFG['diagnose']
    report = dict(inventory_sha256=sha((RUN/'inventory.jsonl').read_bytes()),
                  config=sha((HERE/'real.json').read_bytes()), script=sha(Path(__file__).read_bytes()),
                  code=HERE.name, source_counts=Counter(x['part'] for x in inventory),
                  input_count=len(inventory), media_bytes=sum(x.get('nbytes',0) for x in inventory),
                  rejected=rejected, previous=history, previous_overlap=len(seen & uids),
                  previous_survey=bank_hashes, prior_fingerprints=old_n, clustered=len(hits),
                  admitted=len(admitted), free=free(), allowed=len(admitted) >= size)
    if report['allowed']:
        for key, group in [('reserve',admitted[:CFG['reserve']]),('diagnose',admitted[CFG['reserve']:size])]:
            records(key+'.jsonl',group)
            report[key] = dict(n=len(group), digest=sha((RUN/(key+'.jsonl')).read_bytes()))
    report['free'] = free()
    print(json.dumps(report), flush=True)
    if not (RUN/'admission.json').exists():
        save(RUN/'admission.json', json.dumps(report, indent=2).encode())
    need(report['allowed'], 'not enough eligible videos')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['acquire', 'survey', 'admit'])
    args = parser.parse_args()
    {'acquire':acquire, 'survey':survey, 'admit':admit}[args.step]()
