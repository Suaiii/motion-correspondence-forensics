"""Read-only B2 audit of assigned development media, archives and temporal weights."""

from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from readout import read_json, require, sha, write_json

PAST = Path('runs/r016_temporal_20261210')
TRAINING = Path('runs/r016_training_20261201')
QUALIFICATION = Path('runs/r016_cache_fix_20261212_exact_grid_v2/cache/qualification.jsonl')
HOLDOUT = PAST / 'aigvdb_native_holdout_v1/plan'
RECEIPT = Path('data/dev_test/aigvdbench/RECEIPT.json')
SPLITS = Path('data/video_evidence_expansion_20261008/sources/AIGVDBench')
N2_WINDOWS = PAST / 'native_cohort_v1/result/windows.jsonl'
ROLES = {'real', 'HunyuanVideo', 'Wan2.1'}
REVISION = 'bf48acaa4920990af3dd2a511ea88e63354df305'
XC_FOLDER = Path('cache/xclip-base-patch16-d6184e3')
XC_WEIGHT = 'b5db836d57b7e22001cb2bab581719e910b4c571d926fe839b5d07bc0ba2d03e'


def jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def canonical(row):
    return (row.get('source_video_id') or row['ancestor_id']).removeprefix('youtube:')


def hashes(row):
    return {row[field] for field in ('expected_sha256', 'original_sha256', 'sha256') if row.get(field)}


def role_of(row):
    role = row.get('archive_role') or row.get('generator') or 'real'
    return 'Wan2.1' if role == 'Wan2.1_same_vae' else role


def by_ancestor(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[canonical(row)].append(row)
    return groups


def duplicated(groups):
    reverse = defaultdict(set)
    same_content = Counter()
    for source, rows in groups.items():
        for row in rows:
            for digest in hashes(row):
                reverse[digest].add(source)
                same_content[digest] += 1
    across = [sources for sources in reverse.values() if len(sources) > 1]
    return dict(exact_duplicate_hashes=sum(count > 1 for count in same_content.values()),
                cross_ancestor_hashes=len(across), affected_ancestors=len(set().union(*across)))


def overlap(left, right):
    right_hash = set().union(*(hashes(row) for rows in right.values() for row in rows))
    return dict(source_ids=len(left.keys() & right.keys()),
                exact_sha_ancestors=sum(any(hashes(row) & right_hash for row in rows) for rows in left.values()))


def intake(frozen):
    planned = jsonl(HOLDOUT / 'manifest.jsonl')
    require({row['archive_revision'] for row in planned} == {REVISION}, 'Holdout origin revision')
    transferred = {row['sample_id']: row for row in read_json(HOLDOUT / 'transfer_receipt_v5.json')['verified_media']}
    active = {row['sample_id']: row for row in frozen if row['eligible']}
    require(len(planned) == len(transferred) == 4600 and all(transferred[key]['sha256'] == row['expected_sha256'] for key, row in active.items()), 'Frozen input provenance')
    current = {split: by_ancestor([row for row in active.values() if row['split'] == split])
               for split in ('train', 'calibration', 'development_test')}
    require([len(groups) for groups in current.values()] == [399, 400, 1000], 'Current assigned ancestor counts')
    failed = [row for row in planned if row['sample_id'] not in active]
    require(len(failed) == 3 and len(by_ancestor(failed)) == 1 and all(row['split'] == 'train' for row in failed), 'Unexplained assigned exclusions')
    official = {}
    for split in ('train', 'val', 'test'):
        rows = jsonl(SPLITS / f'Split_{split}.jsonl')
        ids = [match.group(1) for row in rows if (match := re.fullmatch(r'([A-Za-z0-9_-]{11})_\d+_\d+to\d+\.mp4', row['Video_id']))]
        official[split] = set(ids)
    cross_official = official['test'] & (official['train'] | official['val'])
    require(len(cross_official) == 474, 'Official source split intersection')
    require(not (set().union(*(groups.keys() for groups in current.values())) & cross_official), 'Frozen IDs cross official folds')
    old = read_json(RECEIPT)
    require(old['revision'] == REVISION, 'Older receipt origin revision')
    old_groups = by_ancestor(old['files'])
    n2 = jsonl(N2_WINDOWS)
    n3 = jsonl(TRAINING / 'n3/manifest.jsonl')
    external_cal = {name: by_ancestor(jsonl(PAST / directory / 'calibration_manifest.jsonl'))
                    for name, directory in [('OpenVidHD', 'real_cal_openvid_manifest_v2'), ('AIGVDBench prior cal', 'real_cal_aigvdb_v1')]}
    known = {f'frozen_{split}': groups for split, groups in current.items()}
    known.update({f'{pool}_{split}': by_ancestor([row for row in rows if row['split'] == split])
                  for pool, rows in [('N2', n2), ('N3', n3)] for split in ('train', 'calibration', 'development_test')})
    known.update(external_cal)
    n2_train = known['N2_train']
    holdout_groups = {name: groups for name, groups in known.items() if not name.endswith('_train')}
    legacy_checks = {name: overlap(n2_train, right) for name, right in holdout_groups.items()}
    legacy_present = sum(all(row['eligible'] and Path(row['path']).is_file() for row in rows) for rows in n2_train.values())
    legacy_common = sum(len(rows) == 3 and {role_of(row) for row in rows} == ROLES for rows in n2_train.values())
    protected = set().union(*(groups.keys() for groups in known.values()))
    protected_hashes = set().union(*(hashes(row) for groups in known.values() for rows in groups.values() for row in rows))
    remaining_old = {source: rows for source, rows in old_groups.items() if source not in protected
                     and not any(hashes(row) & protected_hashes for row in rows)}
    free_triplets = {source: rows for source, rows in remaining_old.items()
                     if {role_of(row) for row in rows} >= ROLES and len({row['video_id'] for row in rows}) == 1}
    return dict(current={split: dict(ancestors=len(groups), roles=Counter(role_of(row) for rows in groups.values() for row in rows),
                                     duplicates=duplicated(groups)) for split, groups in current.items()},
                frozen_train_vs_cal=overlap(current['train'], current['calibration']),
                frozen_train_vs_dev=overlap(current['train'], current['development_test']),
                assigned_but_failed_ancestors=len(by_ancestor(failed)),
                qualification_failure_reasons=Counter(row.get('reason', 'unavailable') for row in frozen if not row['eligible']),
                official_split_unique_ids={name: len(ids) for name, ids in official.items()}, official_test_others=len(cross_official),
                old_receipt=dict(rows=len(old['files']), ancestors=len(old_groups),
                                 all_same_member_triplets=sum({role_of(row) for row in rows} >= ROLES and len({row['video_id'] for row in rows}) == 1 for rows in old_groups.values()),
                                 duplicates=duplicated(old_groups), with_protected_groups={name: overlap(old_groups, groups) for name, groups in known.items()},
                                 unassigned_rows=sum(map(len, remaining_old.values())), unassigned_ancestors=len(remaining_old),
                                 unassigned_roles=Counter(role_of(row) for rows in remaining_old.values() for row in rows),
                                 available_unassigned_same_member_triplets=len(free_triplets)),
                n2_train=dict(ancestors=len(n2_train), new_to_frozen_train=len(n2_train.keys() - current['train'].keys()),
                              present_pts_qualified_triplets=legacy_present, complete_triplets=legacy_common,
                              duplicates=duplicated(n2_train), fold_intersections=legacy_checks,
                              official_train_or_val=len(n2_train.keys() & cross_official)),
                n3_train=dict(ancestors=len(known['N3_train']), roles=Counter(row.get('generator') or row['real_source']
                              for rows in known['N3_train'].values() for row in rows),
                              overlap_with_frozen_cal=overlap(known['N3_train'], current['calibration']),
                              overlap_with_frozen_dev=overlap(known['N3_train'], current['development_test'])),
                external_calibration={name: len(groups) for name, groups in external_cal.items()})


def media_stream(path):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return stream.start_time, stream.duration, stream.time_base, stream.frames


def audited_window(row):
    start, duration, base, frames = media_stream(row['path'])
    require(base == Fraction(row['stream']['time_base']), 'Time base differs from qualification')
    if start is None or duration is None or start != row['window_start_pts']:
        return 'unknown', frames
    extent = (duration - 1) * base
    return ('at_least_two' if extent >= Fraction(15, 8) else 'short'), frames


def exact_second_window(row, normalize_pixels):
    import av
    import numpy as np

    start = row['window_start_pts'] * Fraction(row['stream']['time_base'])
    targets = [start + 1 + Fraction(step, 8) for step in range(8)]
    times, images = [], []
    with av.open(row['path']) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for frame in container.decode(stream):
            require(frame.pts is not None and frame.time_base is not None, 'Missing decoded PTS')
            timestamp = frame.pts * frame.time_base
            require(not times or timestamp > times[-1], 'Non-increasing decoded PTS')
            times.append(timestamp)
            if timestamp >= targets[0] - 1:
                source = frame.to_ndarray(format='rgb24')
                height, width = source.shape[:2]
                edge = min(height, width)
                top, left = (height - edge) // 2, (width - edge) // 2
                images.append(source[top:top + edge, left:left + edge])
            else:
                images.append(None)
            if timestamp >= targets[-1]:
                break
    require(times and times[0] == start and times[-1] >= targets[-1], 'Decoded coverage incomplete')
    pixels = []
    for target in targets:
        hi = bisect_left(times, target)
        if times[hi] == target:
            pixels.append(images[hi])
        else:
            lo = hi - 1
            require(images[lo] is not None and images[lo].shape == images[hi].shape, 'Changed geometry')
            frac = float((target - times[lo]) / (times[hi] - times[lo]))
            pixels.append(np.rint(images[lo] * (1 - frac) + images[hi] * frac).astype(np.uint8))
    normalize_pixels(pixels)


def windows(rows):
    from cache_native_pairs import normalize_pixels

    coverage, spot = {}, {}
    for split in ('train', 'calibration', 'development_test'):
        groups = by_ancestor([row for row in rows if row['eligible'] and row['split'] == split])
        counts, by_role, candidates = Counter(), defaultdict(Counter), []
        for ancestor, clips in groups.items():
            statuses = []
            for clip in clips:
                try:
                    status, _ = audited_window(clip)
                except (OSError, ValueError) as err:
                    status = f'probe_error:{type(err).__name__}'
                by_role[role_of(clip)][status] += 1
                statuses.append(status)
            if all(status == 'at_least_two' for status in statuses):
                candidates.append(ancestor)
                counts['all_roles_second_window_by_container'] += 1
            else:
                counts['incomplete_or_unverified'] += 1
        candidates.sort(key=lambda key: hashlib.sha256(f'b2_20261213_v1|{split}|{key}'.encode()).digest())
        passes, failures = Counter(), Counter()
        sample = candidates[:8]
        for ancestor in sample:
            for clip in groups[ancestor]:
                try:
                    require(sha(Path(clip['path'])) == clip['expected_sha256'], 'Media bytes differ from receipt')
                    exact_second_window(clip, normalize_pixels)
                except Exception as err:
                    failures[f'{role_of(clip)}:{err}'] += 1
                else:
                    passes[role_of(clip)] += 1
        coverage[split] = dict(ancestors=len(groups), common=counts, by_role=by_role)
        spot[split] = dict(ancestors_sampled=len(sample), pass_by_role=passes, failures=failures,
                           selected_ids_sha256=hashlib.sha256('\n'.join(sample).encode()).hexdigest())
        print('windows audited', split, flush=True)
    return dict(container_timing=coverage, verified_second_window=spot)


def temporal_schema(path):
    import torch

    data = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    state = data.get('model', data)
    tensors = {name: tensor for name, tensor in state.items() if torch.is_tensor(tensor)
               and not name.startswith(('semantic_head.', 'auxiliary_head.', 'classifier.'))}
    require(len(tensors) > 0, f'No temporal state entries: {path}')
    return {name: (list(tensor.shape), str(tensor.dtype)) for name, tensor in tensors.items()}


def pretrained():
    import torch

    torch.set_num_threads(2)
    xclip = XC_FOLDER / 'model.safetensors'
    require(sha(xclip) == XC_WEIGHT, 'X-CLIP byte identity')
    candidates = {
        'prior_same_cohort': (PAST / 'aigvdb_native_holdout_v1/training_full3060/dense', 'AIGVDBench assigned train; same target ancestors and superseded feature layout'),
        'n2_supervised': (TRAINING / 'n2/seed17', 'N2 AIGVDBench labeled training; three roles and normalized 16 fps input'),
        'n3_supervised': (TRAINING / 'n3/seed17', 'GenVideo N3 Kinetics-400 / Pika labeled training on matched 3 fps'),
        'n2_native_supervised': (PAST / 'native_mast_v2/ema_sparse', 'N2 AIGVDBench labeled training; sparse native view'),
        'n3_independent': (PAST / 'independent_long_seed17_v1', 'GenVideo N3 independent continuous/scaled heads; matched 3 fps')}
    target = Path('runs/r016_overnight_20261213_v1/curves/seed101')
    reports = {}
    for arm in ('i1d1', 'i1d0'):
        target_schema = temporal_schema(target / arm / 'update918/checkpoint.pt')
        reports[arm] = {'target_tensor_entries': len(target_schema), 'candidates': {}}
        for name, (directory, training) in candidates.items():
            if name == 'n3_independent':
                older = 'scaled' if arm == 'i1d1' else 'continuous'
                hits = list((directory / older).glob(f'{older}.pt'))
            else:
                hits = sorted(directory.glob(f'**/{arm}.pt'))
            if not hits:
                reports[arm]['candidates'][name] = dict(present=False, directory=str(directory), training=training)
                continue
            file = hits[0]
            other = temporal_schema(file)
            common = target_schema.keys() & other.keys()
            reports[arm]['candidates'][name] = dict(path=str(file), sha256=sha(file), training=training,
                candidates_at_path=len(hits), missing=sorted(target_schema.keys() - other.keys()),
                unexpected=sorted(other.keys() - target_schema.keys()),
                incompatible=[key for key in sorted(common) if target_schema[key] != other[key]],
                identical_schema=target_schema == other)
    return dict(xclip=dict(path=str(xclip), revision='d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6',
                           sha256=XC_WEIGHT, component='frozen Microsoft X-CLIP B/16'), temporal_checkpoints=reports)


def main(root):
    start = time.monotonic()
    require(sha(QUALIFICATION) == '2a40889a8dddc9283363992466d2786a9b41ead723f82518335708371905f622', 'Qualification ledger changed')
    frozen = jsonl(QUALIFICATION)
    inputs = [QUALIFICATION, HOLDOUT / 'manifest.jsonl', HOLDOUT / 'transfer_receipt_v5.json', RECEIPT,
              *sorted(SPLITS.glob('Split_*.jsonl')), N2_WINDOWS, TRAINING / 'n3/manifest.jsonl',
              PAST / 'real_cal_openvid_manifest_v2/calibration_manifest.jsonl', PAST / 'real_cal_aigvdb_v1/calibration_manifest.jsonl']
    write_json(root / 'intake.json', dict(inputs={str(path): sha(path) for path in inputs}, data=intake(frozen)))
    write_json(root / 'weights.json', pretrained())
    write_json(root / 'windows.json', windows(frozen))
    write_json(root / 'b2-exit.json', dict(exit_code=0, wall_seconds=time.monotonic() - start))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
