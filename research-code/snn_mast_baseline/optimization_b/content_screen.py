"""Model-score-independent near-duplicate check on the frozen cohort."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import time

from readout import CACHE, HELPER, SUMMARY, original, read_json, require, sha, write_json
from dev996 import cohort
import numpy as np

SLOTS = (0, 2, 4, 6, 7)
LOOKUP = np.unpackbits(np.arange(256, dtype='u1')[:, None], axis=1).sum(axis=1).astype('u1')
BASIS = np.cos(np.pi / 32 * (np.arange(32) + 0.5) * np.arange(8)[:, None])


def bits(values):
    return np.packbits(values.ravel()).view('<u8')[0]


def signature(row):
    import av
    from PIL import Image

    ordinals = {row['dense_ordinals'][slot]: row['dense_pts'][slot] for slot in SLOTS}
    output, tiles = [], []
    with av.open(row['path']) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for ordinal, frame in enumerate(container.decode(stream)):
            if ordinal not in ordinals:
                continue
            require(frame.pts is not None and frame.pts * frame.time_base == ordinals[ordinal] * stream.time_base, 'Screen frame PTS mismatch')
            frame = frame.reformat(width=160, height=96, format='rgb24')
            rgb = Image.fromarray(frame.to_ndarray())
            gray = rgb.convert('L')
            tiles.append(rgb)
            values = []
            for crop in (gray, gray.crop((16, 10, 144, 86))):
                horizontal = np.asarray(crop.resize((9, 8), Image.Resampling.LANCZOS))
                values.append(bits(horizontal[:, :-1] > horizontal[:, 1:]))
                low = (BASIS @ np.asarray(crop.resize((32, 32), Image.Resampling.LANCZOS)) @ BASIS.T).ravel()
                values.append(bits(low > np.median(low[1:])))
            output.append(values)
            if ordinal == max(ordinals):
                break
    require(len(output) == len(SLOTS), 'Screen frame count')
    return np.asarray(output, dtype='<u8'), tiles


def flag_matches(left, right):
    best = np.zeros(len(right), dtype='u1')
    for shift in (-1, 0, 1):
        a_start, b_start = max(0, shift), max(0, -shift)
        length = len(SLOTS) - abs(shift)
        exclusive = left[a_start:a_start + length] ^ right[:, b_start:b_start + length]
        distances = LOOKUP[exclusive.view('u1').reshape(len(right), length, 4, 8)].sum(axis=-1)
        hits = (distances <= 8).any(axis=-1).sum(axis=-1)
        best = np.maximum(best, hits)
    return best


def contact(root, number, left, right):
    from PIL import Image, ImageDraw

    sheet = Image.new('RGB', (800, 220))
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), f'Candidate {number}  (left video: upper row; right: lower row)', fill='white')
    for line, row in enumerate((left, right)):
        _, frames = signature(row)
        for column, tile in enumerate(frames):
            sheet.paste(tile, (160 * column, 24 + line * 97))
    sheet.save(root / f'candidate-{number:04d}.jpg', quality=86)


def screen(cfg_path, root):
    import torch

    require(not (root / 'content-candidates.json').exists(), 'Screen output already exists')
    begin = time.monotonic()
    cfg = read_json(cfg_path)
    require(sha(CACHE) == cfg['cache_sha256'] and sha(HELPER) == cfg['shared_tool_sha256']
            and sha(SUMMARY) == cfg['summary_sha256'], 'Frozen input changed')
    torch.set_num_threads(2)
    frozen = torch.load(CACHE, map_location='cpu', weights_only=True, mmap=True)
    (indices, _, _), _, retained = cohort(frozen, cfg, rehash=True)
    summary = read_json(SUMMARY)
    checked = {}
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            checkpoint = summary['matrix'][str(seed)][arm]['checkpoints']['918']
            for split, index in indices.items():
                if not (HELPER.parent.parent / 'shared' / f'{seed}-{arm}-918-{split}' / 'ready.json').is_file():
                    continue
                _, info = original(root, cfg, seed, arm, split, index, checkpoint, published_only=True)
                checked[f'{seed}/{arm}/{split}'] = info['sha256']
    counts = Counter(key.rsplit('/', 1)[-1] for key in checked)
    require(counts['development_test'] == 28 and counts['train'] >= 5 and counts['calibration'] >= 4, 'Missing expected publication')
    write_json(root / 'published-audit.json', dict(counts=counts, sha256=checked))
    row_map = {row['sample_id']: index for index, row in enumerate(frozen['rows'])}
    keep = [row_map[row['sample_id']] for row in retained]
    vector = frozen['video'][keep].numpy().astype(np.float64)
    norms = np.linalg.norm(vector, axis=1, keepdims=True)
    require(np.isfinite(vector).all() and np.all(norms > 0), 'Invalid X-CLIP vectors')
    vector /= norms
    fingerprints = []
    failures = []
    for index, row in enumerate(retained):
        try:
            values, _ = signature(row)
        except Exception as error:
            failures.append(dict(sample_id=row['sample_id'], error=str(error)))
            values = np.zeros((5, 4), dtype='<u8')
        fingerprints.append(values)
        if (index + 1) % 400 == 0:
            print('fingerprints', index + 1, flush=True)
    require(not failures or len(fingerprints) == len(retained), 'Incomplete screening output')
    np.save(root / 'fingerprints.npy', np.stack(fingerprints), allow_pickle=False)
    fingerprints = np.stack(fingerprints)
    candidates, comparisons = [], {}
    splits = np.array([row['split'] for row in retained])
    if not failures:
        for left, right in combinations(cfg['rows'], 2):
            left_ids, right_ids = [np.flatnonzero(splits == split) for split in (left, right)]
            comparisons[f'{left}/{right}'] = len(left_ids) * len(right_ids)
            right_hash = fingerprints[right_ids]
            for start in range(0, len(left_ids), 64):
                batch = left_ids[start:start + 64]
                cosine = vector[batch] @ vector[right_ids].T
                for offset, index in enumerate(batch):
                    hash_hits = flag_matches(fingerprints[index], right_hash)
                    for hit in np.flatnonzero((hash_hits >= 4) | (cosine[offset] >= 0.985)):
                        match = right_ids[hit]
                        pair = [retained[index], retained[match]]
                        number = len(candidates) + 1
                        candidates.append(dict(number=number, samples=[r['sample_id'] for r in pair],
                                               splits=[r['split'] for r in pair], hash_hits=int(hash_hits[hit]),
                                               cosine=float(cosine[offset, hit])))
                        contact(root, number, *pair)
            print('screened', left, right, flush=True)
    write_json(root / 'content-candidates.json', dict(config_sha256=sha(cfg_path), commit=(root / 'commit').read_text().strip(),
               metadata_join_rows=len(frozen['rows']), rehashed_collision_files=12, indices_le_i64=cfg['dev996']['indices_le_i64'],
               screened_rows=len(retained), comparisons=comparisons, failures=failures, candidates=candidates,
               wall_seconds=time.monotonic() - begin))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    screen(args.config, args.root)
