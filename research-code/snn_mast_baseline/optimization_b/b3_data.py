"""Build and verify the B3 increment without modifying the frozen cache."""

from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from audit_inputs import N2_WINDOWS, QUALIFICATION, SPLITS, XC_FOLDER, role_of
from coverage import pool
from panels import derive
from readout import CACHE, HELPER, SHARED, SUMMARY, load_config, read_json, require, sha
import torch

DOCS = Path('research/records/2026-12-04-snn-propagation/optimization-b')
B1 = SHARED / 'opt_b/b1_panels_20261213_v3'
FEATURES = ('residual', 'video', 'trajectory')


def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def report(path, data):
    atomic(path, lambda stream: stream.write((json.dumps(data, indent=2, allow_nan=False) + '\n').encode()))


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def context(root):
    cfg_path = root / DOCS / 'B3_V2_CONFIG.json'
    cfg = read_json(cfg_path)
    require(root.resolve() == Path(cfg['run']).resolve(), 'Run path differs from config')
    require(shutil.disk_usage(root).free >= cfg['minimum_free_bytes'], 'Insufficient disk headroom: stop and report')
    return cfg, dict(commit=(root / 'commit').read_text().strip(), config_sha256=sha(cfg_path))


def frozen_inputs(root, cfg):
    panel_path = root / DOCS / 'B1_PANELS_CONFIG.json'
    require(sha(panel_path) == cfg['panel_config_sha256'], 'Panel config hash mismatch')
    panel = load_config(panel_path)
    for path, digest in ((CACHE, panel['cache_sha256']), (HELPER, panel['shared_tool_sha256']),
                         (SUMMARY, panel['summary_sha256'])):
        require(sha(path) == digest, f'Frozen input identity: {path}')
    frozen = torch.load(CACHE, weights_only=True, map_location='cpu', mmap=True)
    identities, masks, _, evidence = derive(frozen, panel)
    return frozen, identities, masks, evidence


def new_rows(root, cfg, frozen):
    receipt = read_json(root / DOCS / 'B1_PANELS_RECEIPT.json')
    for name, field in (('coverage-candidates.json', 'coverage_sha256'), ('coverage-review.json', 'coverage_review_sha256')):
        require(sha(B1 / name) == cfg[field] == receipt['cloud_sha256'][name], f'B1 qualification identity: {name}')
    archive, review = (read_json(B1 / name) for name in ('coverage-candidates.json', 'coverage-review.json'))
    require(review['candidate_source_sha256'] == cfg['coverage_sha256'], 'Coverage review source')
    held = {ancestor for pair in archive['pairs'] if str(pair['number']) in review['manual_holds'] for ancestor in pair['affected']}
    chosen = sorted(set(archive['native_qualified_ancestors']) - held)
    require(len(chosen) == 85 and len(held) == 3 and hashlib.sha256('\n'.join(chosen).encode()).hexdigest()
            == cfg['qualified_ancestors_sha256'] == review['qualified_id_order_sha256'], 'Coverage ancestry mismatch')
    groups = pool(root / DOCS, frozen['rows'])
    require(set(groups) == set(chosen) | held, 'Coverage partition changed')
    test_index = SPLITS / 'Split_test.jsonl'
    require(sha(test_index) == read_json(root / DOCS / 'B2_INTAKE.json')['inputs'][str(test_index)], 'Official source manifest changed')
    official = {row['Video_id'] for row in map(json.loads, test_index.open())}
    increment = []
    for ancestor in chosen:
        rows = groups[ancestor]
        members = {Path(row['path']).name for row in rows}
        require(len(members) == 1 and next(iter(members)) in official and next(iter(members)).startswith(ancestor + '_'), 'Official triplet membership')
        for row in sorted(rows, key=role_of):
            role = role_of(row)
            require(row['label'] == int(role != 'real') and row['split'] == 'train' and row['eligible'], 'Increment identity')
            increment.append(dict(row, archive_role=role, generator=None if role == 'real' else role,
                                  source_video_id=ancestor, official_member=Path(row['path']).name))
    require(len({row['expected_sha256'] for row in increment}) == len(increment) == 255, 'Increment has new duplicates')
    return increment


def bitrate(path):
    data = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                    'stream=bit_rate', '-of', 'json', path], text=True, timeout=30)
    entry, = json.loads(data)['streams']
    value = entry.get('bit_rate')
    return int(value) if value and value.isdecimal() else None


def cpu_prepare(root, cfg, key):
    from audit_native_windows import audit
    from cache_native_pairs import normalize

    start = perf_counter()
    frozen, _, _, panels = frozen_inputs(root, cfg)
    increment = new_rows(root, cfg, frozen)
    ledger = {row['sample_id']: row for row in map(json.loads, QUALIFICATION.open()) if row['eligible']}
    first = min(row['ancestor_id'] for row in frozen['rows'] if row['split'] == 'train')
    replay = [ledger[row['sample_id']] for row in frozen['rows'] if row['ancestor_id'] == first]
    require(len(replay) == 3 and [role_of(row) for row in replay] == sorted(cfg['roles']), 'Replay triplet role order')
    qualified = []
    for position, row in enumerate(replay + increment):
        live = audit(row)
        require(live['eligible'] and all(live[field] == row[field] for field in ('dense_pts', 'dense_ordinals', 'sparse_repeat_map',
                'dense_decoded_sha256', 'window_start_pts')), f'Replay PTS or bytes mismatch ({position}): {live.get("reason")}')
        frames = normalize(live, exact_grid=True)
        require(tuple(frames.shape) == (8, 3, 224, 224) and frames.dtype == torch.float32, 'Normalized frame shape')
        path = root / 'rgb' / f'{position:03}.pt'
        atomic(path, lambda stream: torch.save(frames, stream))
        qualified.append(dict(live, rgb_sha256=sha(path), rgb_value_sha256=tensor_sha(frames), bit_rate=bitrate(live['path'])))
        if (position + 1) % 30 == 0:
            print('CPU source prepare', position + 1, flush=True)
    report(root / 'prepared.json', dict(**key, panels=panels, rows=qualified, cpu_wall_seconds=perf_counter() - start))


def gpu_encode(root, cfg, key):
    from features import REVISION, encode, load_backbone

    start = perf_counter()
    prepared = read_json(root / 'prepared.json')
    require(all(prepared[field] == value for field, value in key.items()), 'Prepared data belongs to another run')
    require(sha(XC_FOLDER / 'model.safetensors') == cfg['xclip_sha256'], 'X-CLIP weights changed')
    frozen = torch.load(CACHE, weights_only=True, map_location='cpu', mmap=True)
    require(frozen['source']['xclip_revision'] == REVISION and frozen['source']['exact_grid'], 'Frozen encoder contract')
    backbone = load_backbone(XC_FOLDER, 'cuda')
    torch.cuda.reset_peak_memory_stats()
    parts, entries, io_time, compute = defaultdict(list), [], 0., 0.
    for offset in range(0, len(prepared['rows']), 3):
        began = perf_counter()
        triplet = prepared['rows'][offset:offset + 3]
        dense = []
        for index, row in enumerate(triplet, offset):
            file = root / 'rgb' / f'{index:03}.pt'
            require(sha(file) == row['rgb_sha256'], 'Prepared RGB artifact identity')
            frames = torch.load(file, map_location='cpu', weights_only=True)
            require(tensor_sha(frames) == row['rgb_value_sha256'], 'Prepared RGB values changed')
            dense.append(frames)
        sparse = [frames[row['sparse_repeat_map']] for frames, row in zip(dense, triplet, strict=True)]
        io_time += perf_counter() - began
        began = perf_counter()
        pixels = torch.stack([frame for pair in zip(dense, sparse, strict=True) for frame in pair]).cuda()
        outputs = {name: value.cpu()[::2].contiguous() for name, value in encode(backbone, pixels).items()}
        torch.cuda.synchronize()
        compute += perf_counter() - began
        for name, value in outputs.items():
            require(value.dtype == torch.float32 and torch.isfinite(value).all(), 'Invalid X-CLIP output')
        if offset == 0:
            lookup = {row['sample_id']: index for index, row in enumerate(frozen['rows'])}
            indices = [lookup[row['sample_id']] for row in triplet]
            replay = {name: float((outputs[name] - frozen[name][indices]).abs().max()) for name in FEATURES}
            report(root / 'feature-replay.json', dict(**key, indices=indices, max_abs_delta=replay))
            require(all(delta == 0 for delta in replay.values()), 'Old replay differs from frozen cache; stop')
            continue
        for name in FEATURES:
            parts[name].append(outputs[name])
        for position, row in enumerate(triplet):
            entries.append(dict(row, cache_index=len(frozen['rows']) + len(entries),
                                feature_sha256={name: tensor_sha(outputs[name][position]) for name in FEATURES}))
    payload = {name: torch.cat(parts[name]) for name in FEATURES}
    payload['rows'] = entries
    for name in FEATURES:
        require(payload[name].shape == (255, *frozen[name].shape[1:]), f'Increment shape: {name}')
    started_io = perf_counter()
    atomic(root / 'increment.pt', lambda stream: torch.save(payload, stream))
    digest = sha(root / 'increment.pt')
    report(root / 'cache.json', dict(**key, increment_sha256=digest, rows=255, ancestors=85,
                gpu_encode_seconds=compute, io_seconds=io_time + perf_counter() - started_io,
                service_wall_seconds=perf_counter() - start, peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                free_bytes=shutil.disk_usage(root).free))


if __name__ == '__main__':
    directory, phase = sys.argv[1:]
    root = Path(directory)
    cfg, key = context(root)
    torch.set_num_threads(2)
    if phase == 'prepare':
        (root / 'rgb').mkdir(exist_ok=True)
        cpu_prepare(root, cfg, key)
    elif phase == 'encode':
        gpu_encode(root, cfg, key)
    else:
        raise ValueError(phase)
