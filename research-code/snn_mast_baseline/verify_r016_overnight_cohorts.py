"""Verify R-016 locked cohorts and feature admission without reading media or using a GPU."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch

from audit_r016_cache_alignment import load, role


ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
DOSES = ('phase_0.125', 'noise_0.125')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, expected):
    require(digest(path) == expected, f'{path}: digest')
    return path


def audit(config, requested):
    torch.set_num_threads(2)
    cfg = read(config)
    v3 = read(verified(config.with_name(cfg['v3_config']), cfg['v3_config_sha256']))
    e2 = read(verified(config.with_name(v3['e2_config']), v3['e2_config_sha256']))
    spec = e2['views']['exact']
    exact = load(verified(Path(spec['path']), spec['sha256']))
    rows = exact['rows']
    split_ancestors = defaultdict(set)
    for row in rows:
        split_ancestors[row['split']].add(row['ancestor_id'])
    require({k: len(v) for k, v in split_ancestors.items()} == e2['ancestors']
            and dict(Counter(r['split'] for r in rows)) == e2['rows']
            and all(not (a & b) for a, b in itertools.combinations(split_ancestors.values(), 2)),
            'Training, calibration or development split contract')
    root = Path(cfg['output'])
    receipt_path = root / 'cohorts_receipt.json'
    receipt = read(receipt_path)
    lock_sha = receipt['cohorts_sha256']
    lock = read(verified(root / 'cohorts.json', lock_sha))
    keys = dict(config_sha256=digest(config), cache_sha256=spec['sha256'], code_commit=receipt['code_commit'])
    require(all(receipt[k] == lock[k] == v for k, v in keys.items()), 'Cohort provenance')
    require(receipt['config_selection'] == cfg['cohorts'], 'Cohort selection parameters')

    by_ancestor = {}
    for i, row in enumerate(rows):
        if row['split'] != 'development_test':
            continue
        group = by_ancestor.setdefault(row['ancestor_id'], {})
        r = role(row)
        require(r not in group and row['label'] == int(r != 'real'), 'Development role or label')
        group[r] = i
    require(len(by_ancestor) == 1000 and all(set(g) == set(ROLES) for g in by_ancestor.values()), 'Development triplets')

    def archive(entry):
        return read(verified(Path(entry['path']), entry['sha256']))['rows']

    previous = {name: archive(cfg[name]) for name in ('old_pilot', 'old_holdout')}
    exclusions = {name: {r['ancestor_id'] for r in data} for name, data in previous.items()}
    for i, entry in enumerate(v3['exposed']):
        path = verified(Path(entry['path']), entry['sha256'])
        exclusions[f'E2_{i}'] = {json.loads(line)['ancestor_id'] for line in path.read_text().splitlines()}
    for i, entry in enumerate(v3['engineering_exclusions']):
        exclusions[f'engineering_{i}'] = {r['ancestor_id'] for r in archive(entry)}
    for name, entry in cfg.get('additional_exposed', {}).items():
        exclusions[name] = {r['ancestor_id'] for r in archive(entry)}
    excluded = set().union(*exclusions.values())
    pool = set(by_ancestor) - excluded
    require(excluded <= by_ancestor.keys() and len(excluded) == receipt['exclusion_union']
            and len(pool) == receipt['pool_before_independent']
            and {k: len(v) for k, v in exclusions.items()} == receipt['exclusions'], 'Exposure exclusions')
    expected = {name: [by_ancestor[r['ancestor_id']][r['role']] for r in data] for name, data in previous.items()}
    for name, data in previous.items():
        require(all(rows[i]['sample_id'] == r['sample_id'] and rows[i]['label'] == r['label']
                    for i, r in zip(expected[name], data, strict=True)), f'{name}: archive identity')
    for name, rule in cfg['cohorts'].items():
        salt = rule['salt']
        chosen = sorted(pool, key=lambda g: (hashlib.sha256(f'{salt}:{g}'.encode()).hexdigest(), g))[:rule['groups']]
        require(len(chosen) == rule['groups'], f'{name}: cohort size')
        expected[name] = [by_ancestor[g][r] for g in chosen for r in ROLES]
        pool.difference_update(chosen)
    require(len(pool) == receipt['unassigned'] and lock['cohorts'] == expected, 'Locked order or overlap')
    cohort_sizes = {}
    for name, ids in expected.items():
        sample_sha = hashlib.sha256(''.join(f"{rows[i]['sample_id']}\n" for i in ids).encode()).hexdigest()
        require(sample_sha == receipt['ordered_sample_id_sha256'][name] and len(set(ids)) == len(ids), f'{name}: sample digest or duplication')
        cohort_sizes[name] = len(ids) // 3

    checks = {}
    for name in requested:
        ids = expected[name]
        group = root / name
        path = group / 'features_receipt.json'
        mark = read(path)
        require(mark['group'] == name and mark['n'] == len(ids) // 3 and mark['cohorts_sha256'] == lock_sha
                and all(mark[k] == v for k, v in keys.items()), f'{name}: feature provenance')
        data = torch.load(verified(group / 'features.pt', mark['artifact_sha256']), map_location='cpu', weights_only=True)
        ledger = read(verified(group / 'delivery.json', mark['delivery_sha256']))
        features = data['features']
        reference = exact['residual'][ids]
        require(list(data['indices']) == ids and set(features) == {'zero', *DOSES}
                and all(t.shape == reference.shape and torch.isfinite(t).all().item() for t in features.values())
                and len(ledger['delivery']) == len(ids), f'{name}: row, shape or value mismatch')
        zero_max = (features['zero'] - reference).abs().max().item()
        require(mark['zero_feature_max'] == zero_max <= cfg['zero_feature_atol'], f'{name}: zero-dose cache mismatch')
        count = {d: Counter({r: 0 for r in ROLES}) for d in DOSES}
        unchanged = []
        for j, (i, audit) in enumerate(zip(ids, ledger['delivery'], strict=True)):
            for d in DOSES:
                entry = audit[d]
                dose = entry['dose']
                within = abs(dose / .125 - 1) <= v3['dose_relative_tolerance']
                require(math.isfinite(dose) and dose >= 0 and entry['outside_tolerance'] == (not within), f'{name}: invalid dose')
                if d.startswith('phase'):
                    available = entry['source_direction_mae']
                    require(math.isfinite(available) and available >= 0 and entry['insufficient_direction'] == (available < .125), f'{name}: invalid phase direction')
                    valid = within and available >= .125
                elif v3.get('noise_protocol') == 'headroom_antithetic':
                    mean = entry['signed_mean']
                    require(math.isfinite(mean), f'{name}: invalid antithetic noise')
                    valid = within and not entry['insufficient_symmetric_headroom'] and abs(mean) <= 1e-5
                else:
                    valid = within
                require(entry['eligible'] == valid, f'{name}: dose predicate mismatch')
                stable = torch.equal(features[d][j], features['zero'][j])
                require(valid or stable, f'{name}: missing fallback')
                if valid and stable:
                    unchanged.append((j, d))
                count[d][role(rows[i])] += valid
        expected_noop = [(x['pos'], x['view']) for x in ledger['unexpected']]
        admitted = not unchanged and all(n >= cohort_sizes[name] * v3['minimum_role_valid_fraction'] for c in count.values() for n in c.values())
        require(unchanged == expected_noop and count == {d: Counter(c) for d, c in mark['valid_by_role'].items()}
                and admitted == mark['dose_admission'], f'{name}: admission mismatch')
        checks[name] = dict(feature_receipt_sha256=digest(path), valid_by_role=count, groups=cohort_sizes[name],
                            zero_feature_max=zero_max, dose_admission=admitted, unchanged_eligible=len(unchanged))
    return dict(**keys, cohort_receipt_sha256=digest(receipt_path), cohorts_sha256=lock_sha, cohort_sizes=cohort_sizes,
                exclusion_union=len(excluded), independent_overlap=0, unassigned=len(pool),
                split_ancestors={k: len(v) for k, v in split_ancestors.items()}, features=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('--features', nargs='*', default=[])
    a = p.parse_args()
    print(json.dumps(audit(a.config, a.features), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
