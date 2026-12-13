"""Materialize the paired 320-pixel view while retaining frozen original rows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

from audit_inputs import QUALIFICATION, XC_FOLDER
from b3_data import FEATURES, atomic, report, tensor_sha
from b4_protocol import DEV, context, inputs
from readout import read_json, require, sha
import numpy as np
import torch


def index(root, cfg):
    frozen, indices, layouts, panel = inputs(root, cfg)
    require(sha(QUALIFICATION) == cfg['qualification_sha256'], 'Qualification identity')
    with QUALIFICATION.open() as source:
        qualified = {row['sample_id']: row for row in map(json.loads, source) if row['eligible']}
    selected = sorted(set(indices['train']) | set(indices['calibration']) |
                      set(layouts[str(cfg['sensitivity_panel'])].ravel()))
    require(len(selected) == 4576, 'Selected row count')
    by_group = defaultdict(list)
    roles = defaultdict(set)
    for i in selected:
        row = frozen['rows'][i]
        audited = qualified[row['sample_id']]
        require(all(audited[field] == value for field, value in row.items()), 'Cache and qualification row mismatch')
        by_group[row['split'], row['ancestor_id']].append((int(i), audited))
        roles[row['split']].add(row['archive_role'])
    keys = sorted(by_group, key=lambda key: (key[0] != 'train', key))
    groups = [sorted(by_group[key], key=lambda item: item[1]['archive_role']) for key in keys]
    expected = {'real', 'HunyuanVideo', 'Wan2.1'}
    require(roles['train'] == roles[DEV] == expected and roles['calibration'] == {'real'}, 'Group roles')
    require(all({row['archive_role'] for _, row in group} == roles[group[0][1]['split']]
                for group in groups), 'Group membership')
    return frozen, groups, panel


def shrink(pixels, edge):
    side = pixels[0].shape[0]
    require(side > edge and all(image.shape == (side, side, 3) and image.dtype == np.uint8
                               for image in pixels), 'Invalid square or 320-pixel downscale')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-video_size', f'{side}x{side}', '-framerate', '8', '-i', 'pipe:0',
           '-vf', f'scale={edge}:{edge}:flags=area+accurate_rnd', '-filter_threads', '1',
           '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    result = subprocess.run(cmd, input=np.stack(pixels).tobytes(), capture_output=True, check=True, timeout=60)
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(8, edge, edge, 3)


def prepare(root, cfg, key, number, groups):
    from audit_native_windows import audit
    from cache_native_pairs import interpolate_grid, normalize_pixels

    started = perf_counter()
    data, evidence = [], []
    for group in groups:
        dense = []
        for i, row in group:
            live = audit(row)
            fields = ('dense_pts', 'dense_ordinals', 'sparse_repeat_map', 'dense_decoded_sha256', 'window_start_pts')
            require(live['eligible'] and all(live[field] == row[field] for field in fields),
                    f'Native source audit failed at row {i}: {live.get("reason")}')
            pixels = interpolate_grid(live)
            original = normalize_pixels(pixels)
            short = normalize_pixels(shrink(pixels, cfg['short_edge']))
            delta = (short - original).abs()
            require(original.shape == short.shape == (8, 3, 224, 224) and
                    torch.isfinite(short).all() and delta.max() > 0, f'Short view invalid at row {i}')
            entry = dict(row=i, sample_id=row['sample_id'], ancestor_id=row['ancestor_id'],
                         role=row['archive_role'], split=row['split'], label=row['label'], media_sha256=row['expected_sha256'],
                         native_pts=row['dense_pts'], window_start_pts=row['window_start_pts'],
                         time_base=row['stream']['time_base'], square_edge=pixels[0].shape[0],
                         pixel_mae=float(delta.mean()), pixel_max=float(delta.max()),
                         original_rgb_sha256=tensor_sha(original), short_rgb_sha256=tensor_sha(short))
            evidence.append(entry)
            dense.append(short)
            if number == 0:
                dense.append(original)
        data.append(torch.stack(dense))
    chunk = root / 'chunks' / f'{number:04}'
    chunk.mkdir(parents=True, exist_ok=True)
    rgb = chunk / 'rgb.pt'
    atomic(rgb, lambda output: torch.save(data, output))
    report(chunk / 'prepared.json', dict(**key, rows=evidence, rgb_sha256=sha(rgb),
                                         seconds=perf_counter() - started, free_bytes=shutil.disk_usage(root).free))


def encode_chunk(root, cfg, key, number, frozen, groups):
    from features import REVISION, encode, load_backbone

    started = perf_counter()
    chunk = root / 'chunks' / f'{number:04}'
    prep = read_json(chunk / 'prepared.json')
    rgb = chunk / 'rgb.pt'
    require(all(prep[name] == value for name, value in key.items()) and
            sha(rgb) == prep['rgb_sha256'] and frozen['source']['xclip_revision'] == REVISION and
            sha(XC_FOLDER / 'model.safetensors') == cfg['xclip_sha256'], 'Extractor input identity')
    data = torch.load(rgb, weights_only=True, map_location='cpu', mmap=True)
    by_index = {record['row']: record for record in prep['rows']}
    require(len(data) == len(groups) and len(by_index) == sum(map(len, groups)), 'Chunk RGB shape')
    backbone = load_backbone(XC_FOLDER, 'cuda')
    limits = {name: 0.0 for name in FEATURES}
    values, ordered = [], []
    torch.cuda.reset_peak_memory_stats()
    compute = 0.
    for group, stored in zip(groups, data, strict=True):
        indices = [i for i, _ in group]
        entry = [by_index[i] for i in indices]
        require(all(record['sample_id'] == row['sample_id'] for record, (_, row) in zip(entry, group, strict=True)),
                'Feature row join')
        onset = perf_counter()
        for offset, view in enumerate(('short', 'original') if number == 0 else ('short',)):
            dense = stored[offset::2] if number == 0 else stored
            require(all(tensor_sha(value) == record[f'{view}_rgb_sha256']
                        for value, record in zip(dense, entry, strict=True)), 'RGB row identity')
            sparse = [frames[row['sparse_repeat_map']] for frames, (_, row) in zip(dense, group, strict=True)]
            batch = torch.stack([value for pair in zip(dense, sparse, strict=True) for value in pair])
            features = {name: tensor.cpu()[::2].contiguous()
                        for name, tensor in encode(backbone, batch.cuda()).items()}
            if view == 'original':
                for name in FEATURES:
                    limits[name] = max(limits[name], float((features[name] - frozen[name][indices]).abs().max()))
                require(max(limits.values()) == 0, 'Original seven-channel and auxiliary feature replay differs')
                continue
            residual = features['residual']
            require(residual.dtype == torch.float32 and residual.shape == (len(group), 8, 7, 14, 14)
                    and residual.isfinite().all(), 'Short feature shape or nonfinite value')
            deltas = (residual - frozen['residual'][indices]).abs().flatten(1)
            for record, tensor, delta in zip(entry, residual, deltas, strict=True):
                require(delta.max() > 0, 'Short feature aliases the original')
                record.update(feature_sha256=tensor_sha(tensor), feature_mae=float(delta.mean()),
                              feature_max=float(delta.max()))
            values.append(residual)
            ordered.extend(entry)
        compute += perf_counter() - onset
    payload = dict(indices=torch.tensor([item['row'] for item in ordered]), residual=torch.cat(values))
    target = chunk / 'short.pt'
    atomic(target, lambda output: torch.save(payload, output))
    report(chunk / 'complete.json', dict(**key, rows=ordered, short_sha256=sha(target),
              original_replay=limits if number == 0 else None, compute_seconds=compute,
              worker_seconds=perf_counter() - started, peak_bytes=torch.cuda.max_memory_allocated(),
              free_bytes=shutil.disk_usage(root).free))


def assemble(root, cfg, key, frozen, groups, panel):
    chunks = [groups[i:i + cfg['chunk_ancestors']] for i in range(0, len(groups), cfg['chunk_ancestors'])]
    result = torch.zeros_like(frozen['residual'])
    covered = torch.zeros(len(result), dtype=torch.bool)
    entries, receipts = [], []
    for number, group in enumerate(chunks):
        chunk = root / 'chunks' / f'{number:04}'
        status = read_json(chunk / 'complete.json')
        archive = chunk / 'short.pt'
        require(all(status[k] == value for k, value in key.items()) and
                sha(archive) == status['short_sha256'], 'Chunk receipt binding')
        data = torch.load(archive, weights_only=True, map_location='cpu', mmap=True)
        expected = [i for members in group for i, _ in members]
        require(data['indices'].tolist() == expected and len(status['rows']) == len(expected)
                and not covered[expected].any(), 'Chunk index disjointness')
        for i, tensor, row in zip(expected, data['residual'], status['rows'], strict=True):
            require(row['row'] == i and row['sample_id'] == frozen['rows'][i]['sample_id']
                    and tensor_sha(tensor) == row['feature_sha256'], 'Short row corruption')
        result[expected], covered[expected] = data['residual'], True
        entries.extend(status['rows'])
        receipts.append(sha(chunk / 'complete.json'))
    target = root / 'short.pt'
    atomic(target, lambda output: torch.save(dict(residual=result, covered=covered), output))
    report(root / 'views.json', dict(**key, panel=panel, rows=entries, chunk_receipt_sha256=receipts,
                                    sha256=sha(target), covered=int(covered.sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=('index', 'prepare', 'encode', 'assemble'))
    parser.add_argument('number', nargs='?', type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root
    cfg, key = context(root)
    frozen, groups, panel = index(root, cfg)
    if args.stage == 'index':
        report(root / 'view-plan.json', dict(**key, groups=len(groups), panel=panel,
                  chunks=(len(groups) + cfg['chunk_ancestors'] - 1) // cfg['chunk_ancestors']))
    elif args.stage == 'assemble':
        assemble(root, cfg, key, frozen, groups, panel)
    else:
        start = args.number * cfg['chunk_ancestors']
        block = groups[start:start + cfg['chunk_ancestors']]
        require(bool(block), 'Empty view block')
        if args.stage == 'prepare':
            prepare(root, cfg, key, args.number, block)
        else:
            encode_chunk(root, cfg, key, args.number, frozen, block)


if __name__ == '__main__':
    main()
