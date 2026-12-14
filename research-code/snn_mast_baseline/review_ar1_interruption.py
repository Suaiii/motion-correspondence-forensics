"""Read-only check of A-R1 v3 interrupted at native encoding; no model scoring."""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as src:
        for block in iter(lambda: src.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def audit():
    runs = Path('/root/autodl-tmp/cvpr27/runs')
    ab = runs / 'snn_ab_20261213_v1'
    a = ab / 'mech_a/ar1_codec_pair_v3'
    cfg = next((a / 'snapshot').rglob('AR1_CONFIG_20261213.json'))
    conf = sha(cfg)
    assert conf == '8312eaa753948a48c4d7123f6a17794bd9cc396bc502429e546b2c16ec67547f'
    c = json.loads(cfg.read_text())
    cache = runs / 'r016_cache_fix_20261212_exact_grid_v2/cache/dense.pt'
    assert sha(cache) == c['cache_sha256']
    rows = torch.load(cache, map_location='cpu', mmap=True, weights_only=True)['rows']
    entry = c['panels']['993']
    path = (ab / c['reference']).with_name(entry['file'])
    assert sha(path) == entry['sha256']
    groups = {}
    for i in np.load(path, allow_pickle=False):
        groups.setdefault(rows[i]['ancestor_id'], []).append(int(i))
    assert len(groups) == 993 and all(len(ids) == 3 for ids in groups.values())
    e = c['panels']['989']
    smaller = path.with_name(e['file'])
    assert sha(smaller) == e['sha256']
    main = {rows[i]['ancestor_id'] for i in np.load(smaller, allow_pickle=False)}
    salt = c['selection_salt'] + chr(0)
    pilot = sorted(main, key=lambda x: (hashlib.sha256((salt+x).encode()).digest(), x))[:12]
    order = pilot + sorted(set(groups) - set(pilot))
    progress = {}
    durations, check_count = [], 0
    for name in ['rgb', 'features']:
        all_seals = sorted((a/name).glob('*.json'))
        assert {x.stem for x in all_seals} == {x.stem for x in (a/name).glob('*.npz')}
        index = {}
        for f in all_seals:
            artifact = f.with_suffix('.npz')
            m = json.loads(f.read_text())
            assert m['config_sha256'] == conf and m['artifact_sha256'] == sha(artifact)
            with np.load(artifact, allow_pickle=False) as z:
                ids = z['indices'].tolist()
            g = rows[ids[0]]['ancestor_id']
            assert ids == groups[g] and int(f.stem) == min(ids) and g not in index
            index[g] = m['artifact_sha256']
            if name == 'features':
                assert m['cache_max_difference'] <= c['feature_replay_tolerance']
                continue
            assert m['ancestor'] == g
            for i, v in zip(ids, m['videos'], strict=True):
                r = rows[i]
                assert (r['sample_id'], r['expected_sha256'], r['archive_role']) == (
                    v['sample_id'], v['source_sha256'], v['role'])
                assert v['ancestor_id'] == g
                for level in ('23', '32'):
                    item = v['outputs'][level]
                    assert item['relative_pts_match'] and item['frame_count'] == v['frame_count']
                    check_count += 1
                    if v['role'] == 'real' and level == '23':
                        durations.append(item['encode_s'])
        assert set(index) == set(order[:len(index)])
        progress[name] = dict(groups=len(index), main=len(set(index) & main),
                              ordered_sha256=hashlib.sha256(''.join(index[k] for k in order[:len(index)]).encode()).hexdigest())
    failed = (a/'full.log').read_text()
    assert 'timed out after 240 seconds' in failed
    file = Path(re.findall(r"'-i', '([^']+)'", failed)[-1])
    next_group = order[progress['rgb']['groups']]
    candidate = next(rows[i] for i in groups[next_group] if rows[i]['archive_role'] == 'real')
    assert sha(file) == candidate['expected_sha256']
    media = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                    '-show_entries', 'stream=width,height,nb_frames,avg_frame_rate,duration,time_base',
                                    '-of', 'json', str(file)], text=True, timeout=20)
    statuses = {p: (a/p).read_text().strip() for p in ['pilot.exit','full.exit','diagnostic-control/exit',
                                                        'independent-operating/exit','final-receipt/exit']}
    return dict(run=a.name, config_sha256=conf, exits=statuses, progress=progress, verified_pts_receipts=check_count,
                remaining=len(groups)-progress['rgb']['groups'], timeout_seconds=240, crf=23,
                next_group_min_index=min(groups[next_group]), source_sha256=candidate['expected_sha256'],
                stream=json.loads(media)['streams'][0], real_crf23_seconds_median_p95_max=np.quantile(durations, [.5,.95,1]).tolist(),
                available_GiB=round(shutil.disk_usage(a).free / 2**30, 2))


if __name__ == '__main__':
    print(json.dumps(audit(), allow_nan=False))
