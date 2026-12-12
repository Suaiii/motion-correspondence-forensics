"""Re-extract original-media samples without relying on cached feature ordering."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from audit_native_windows import audit, file_hash, read_jsonl
from cache_native_pairs import normalize
from cache_real_calibration_cohort import decode_row
from features import encode, load_backbone


FEATURES = ('residual', 'video', 'trajectory')
IDENTITY = ('sample_id', 'ancestor_id', 'split', 'label', 'condition', 'real_source', 'generator')


def role(row):
    return row.get('archive_role') or row.get('generator') or 'real'


def order_digest(rows):
    ids = [row['sample_id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate sample IDs')
    return hashlib.sha256(json.dumps(ids, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def select(rows, seed, total=None, per_stratum=None):
    def key(i):
        return hashlib.sha256(f"{seed}:{rows[i]['sample_id']}".encode()).digest()

    ranked = sorted(range(len(rows)), key=key)
    if total is not None:
        return ranked[:total]
    counts = Counter()
    selected = []
    for i in ranked:
        row = rows[i]
        group = (row['split'], role(row))
        if counts[group] < per_stratum:
            selected.append(i)
            counts[group] += 1
    return selected


def load(path):
    data = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    rows = data['rows']
    ordered = order_digest(rows)
    if any(len(data[name]) != len(rows) for name in FEATURES):
        raise ValueError(f'{path}: inconsistent tensor row count')
    if data.get('source', {}).get('ordered_sample_id_sha256', ordered) != ordered:
        raise ValueError(f'{path}: ordered sample ID checksum mismatch')
    return data


def identity_check(row, original):
    if any(row[k] != original[k] for k in IDENTITY):
        raise ValueError(f"identity conflicts with original manifest: {row['sample_id']}")
    for key in ('path', 'expected_sha256', 'archive_role'):
        if key in row and key in original and row[key] != original[key]:
            raise ValueError(f"{key} conflicts with source receipt: {row['sample_id']}")


def normalize_pair(row, *, exact_grid=False):
    detail = audit(row)
    if not detail['eligible']:
        raise ValueError(f"{row['sample_id']}: {detail.get('reason')}")
    for key in ('dense_ordinals', 'dense_pts', 'dense_decoded_sha256', 'sparse_repeat_map'):
        if key in row and detail[key] != row[key]:
            raise ValueError(f"{row['sample_id']}: native audit changed {key}")
    dense = normalize(detail, exact_grid=exact_grid)
    return dense, dense[detail['sparse_repeat_map']]


def stats(rows, expected_native=False):
    groups = defaultdict(list)
    for row in rows:
        if row['label'] != int(role(row) != 'real'):
            raise ValueError(f"role and label disagree: {row['sample_id']}")
        groups[row['ancestor_id']].append(row)
    if any(len({r['split'] for r in g}) != 1 for g in groups.values()):
        raise ValueError('an ancestor belongs to multiple splits')
    if expected_native:
        for group in groups.values():
            expected = {'real'} if group[0]['split'] == 'calibration' else {'real', 'HunyuanVideo', 'Wan2.1'}
            if len(group) != len(expected) or {role(r) for r in group} != expected:
                raise ValueError('invalid native source triplet or calibration singleton')
    return dict(rows=len(rows), ordered_sample_id_sha256=order_digest(rows),
                split_role=dict(Counter(f"{r['split']}:{role(r)}" for r in rows)),
                split_ancestors=dict(Counter(g[0]['split'] for g in groups.values())))


def compare(features, cache, i, config):
    errors = {}
    agree = True
    for name in FEATURES:
        actual, stored = features[name], cache[name][i]
        errors[name] = (actual - stored).abs().max().item()
        agree &= torch.allclose(actual, stored, atol=config['atol'], rtol=config['rtol'])
    return agree, errors


def audit_cache(backbone, paths, originals, config, mode, detail, device):
    datasets = {key: load(path) for key, path in paths.items()}
    first = next(iter(datasets.values()))
    rows = first['rows']
    exact_grid = first.get('source', {}).get('exact_grid', False)
    if any(d.get('source', {}).get('exact_grid', False) != exact_grid for d in datasets.values()):
        raise ValueError('paired caches disagree on time grid')
    if any(data['rows'] != rows for data in datasets.values()):
        raise ValueError('paired caches disagree on row metadata')
    for row in rows:
        identity_check(row, originals[row['sample_id']])
    current = stats(rows, mode in ('old', 'fixed'))
    if mode in ('old', 'fixed') and (len(rows) != config['expected_rows'] or
            current['split_ancestors'] != config['expected_ancestors']):
        raise ValueError(f'unexpected native cohort: {current}')
    if mode == 'fixed':
        if any('ordered_sample_id_sha256' not in d['source'] for d in datasets.values()):
            raise ValueError('rebuilt cache is missing its order marker')
        if rows != sorted(rows, key=lambda row: (row['ancestor_id'], role(row))):
            raise ValueError('rebuilt rows do not follow the producer append order')
    selected = select(rows, config['audit_seed'], **(
        {'total': config['old_sample_n']} if mode == 'old' else {'per_stratum': config['per_stratum_n']}))
    wrong_order = {r['sample_id']: i for i, r in enumerate(sorted(
        rows, key=lambda r: (r['ancestor_id'], role(r))))} if mode == 'old' else {}
    mismatches = Counter({name: 0 for name in paths})
    restored = Counter({name: 0 for name in paths})
    largest = {name: Counter() for name in paths}
    # Reconstruct the original batch shape and slot to avoid comparing across GPU kernels.
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if mode in ('old', 'fixed'):
            group = row['ancestor_id']
        elif mode == 'historical_calibration':
            group = i // 4
        else:
            group = i
        groups[group].append(i)
    wanted = set(selected)
    for members in groups.values():
        if wanted.isdisjoint(members):
            continue
        if mode in ('old', 'fixed'):
            members.sort(key=lambda i: role(rows[i]))
        pixels = []
        for i in members:
            row = rows[i]
            if mode == 'historical_calibration':
                pixels.append(decode_row(dict(originals[row['sample_id']])))
            else:
                pixels.extend(normalize_pair(row, exact_grid=exact_grid))
        outputs = {k: v.cpu() for k, v in encode(backbone, torch.stack(pixels).to(device)).items()}
        for j, i in enumerate(members):
            if i not in wanted:
                continue
            for arm, (name, data) in enumerate(datasets.items()):
                features = {k: v[j * len(datasets) + arm] for k, v in outputs.items()}
                agree, errors = compare(features, data, i, config)
                mismatches[name] += int(not agree)
                other = wrong_order.get(rows[i]['sample_id'])
                corrected = None if other is None else compare(features, data, other, config)[0]
                restored[name] += int(bool(corrected))
                if agree or corrected:
                    aligned_errors = errors if agree else compare(features, data, other, config)[1]
                    for key, value in aligned_errors.items():
                        largest[name][key] = max(largest[name][key], value)
                detail.write(json.dumps(dict(cache=name, index=i, sample_id=rows[i]['sample_id'],
                    matches=agree, max_absolute_error=errors, original_append_index=other,
                    matches_original_append_index=corrected)) + '\n')
    return dict(**current, exact_grid=exact_grid, sampled_rows=len(selected), sampled_split_role=dict(Counter(
        f"{rows[i]['split']}:{role(rows[i])}" for i in selected)), same_index_mismatches=dict(mismatches),
        original_append_index_matches=dict(restored) if wrong_order else None,
        aligned_max_absolute_error={k: dict(v) for k, v in largest.items()},
        cache_sha256={k: file_hash(v) for k, v in paths.items()})


def main():
    from cache_aigvdb_native_holdout import manifest_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('mode', choices=('old', 'fixed', 'historical'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    old = args.project / config['old_run']
    cohort = old / config['native_cohort']
    back_path = args.project / config['checkpoint']
    if file_hash(back_path / 'model.safetensors') != config['reference_weight_sha256']:
        raise ValueError('unexpected X-CLIP checkpoint')
    torch.set_num_threads(2)
    backbone = load_backbone(back_path, args.device)
    started = perf_counter()
    result = {}
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'sample_detail.jsonl').open('x') as detail:
        if args.mode == 'historical':
            for rel in config['historical_paths']:
                root = old / rel
                pair = root.name == 'cache'
                manifests = {r['sample_id']: r for r in read_jsonl(root / (
                    'qualification.jsonl' if pair else 'calibration_manifest.jsonl'))}
                paths = ({name: root / f'{name}.pt' for name in ('dense', 'sparse')} if pair else
                         {'calibration': root / 'calibration_features.pt'})
                result[rel] = audit_cache(backbone, paths, manifests, config,
                    'historical_pair' if pair else 'historical_calibration', detail, args.device)
        else:
            inputs = manifest_rows(read_jsonl(cohort / 'plan/manifest.jsonl'),
                json.loads((cohort / 'plan/transfer_receipt_v5.json').read_text()), cohort)
            root = cohort / 'cache' if args.mode == 'old' else args.project / config['new_run'] / 'cache'
            result[args.mode] = audit_cache(backbone, {name: root / f'{name}.pt' for name in ('dense', 'sparse')},
                {r['sample_id']: r for r in inputs}, config, args.mode, detail, args.device)
    result['batch_policy'] = 'replicate producer batch shape and row slot'
    result['elapsed_seconds'] = perf_counter() - started
    result['config_sha256'] = file_hash(args.config)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
