"""Cross-check compact R-016 microdose summaries without opening clip-level predictions."""
import argparse
import json
import math
from pathlib import Path
import statistics


ARMS = ('i1d1', 'i1d0')
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
DOSES = ('phase_0.125', 'noise_0.125')
ALPHAS = ('0.05', '0.01')
STEPS = ('918', '3060')


def read(path):
    return json.loads(path.read_text())


def verify(result, clean, features, v3):
    n = features['features']['seed_replication']['groups']
    f = result['features_receipt']
    cohort = features['features']['seed_replication']
    seeds = clean['paired_seeds']
    draws = clean['bootstrap_draws']
    if (len(seeds) != 14 or len(set(seeds)) != 14 or n != 200 or result['paired_seeds'] != seeds
            or result['bootstrap_draws'] != draws or draws < 4000 or not cohort['dose_admission']
            or not f['dose_admission'] or f['n'] != n or f['cohorts_sha256'] != features['cohorts_sha256']
            or f['valid_by_role'] != cohort['valid_by_role'] or result['matrix'] != clean['matrix']):
        raise ValueError('Training identity, cohorts, delivery or bootstrap contract differs')
    zero = result['max_zero_delta']
    if (set(zero) != {f'{s}/{a}/{u}' for s in seeds for a in ARMS for u in STEPS}
            or not all(0 <= v <= v3['zero_tolerance'] for v in zero.values())):
        raise ValueError('Zero-dose replay coverage or tolerance differs')
    e = result['estimates']
    contrast = 'snn_minus_continuous'
    tolerance = 1e-12
    checked = 0

    def close(a, b, context):
        if not math.isclose(a, b, rel_tol=0, abs_tol=tolerance):
            raise ValueError(f'{context}: {a} differs from {b}')

    def record(row, label):
        nonlocal checked
        x = row['seed_points']
        if len(x) != len(seeds) or not all(map(math.isfinite, x)):
            raise ValueError(f'{label}: invalid seed points')
        close(row['point'], statistics.mean(x), label)
        close(row['seed_sample_sd'], statistics.stdev(x), label)
        if row['positive_seeds'] != sum(v > 0 for v in x):
            raise ValueError(f'{label}: sign count differs')
        if not 0.9 * draws <= row['valid_draws'] <= draws:
            raise ValueError(f'{label}: invalid bootstrap counts')
        for k in ('seed_and_ancestor_ci95', 'fixed_seed_ci95'):
            lo, hi = row[k]
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError(f'{label}/{k}: invalid interval')
        checked += 1
        return x

    change = e['3060_minus_918']
    for name in e[STEPS[0]]:
        left, right = [e[u][name] for u in STEPS]
        delta = change[name]
        for k in (*ARMS, contrast):
            for u, r in zip(STEPS, (left, right)):
                record(r[k], f'{u}/{name}/{k}')
            d = record(delta['gap_change' if k == contrast else k], f'change/{name}/{k}')
            for x, y, z in zip(left[k]['seed_points'], right[k]['seed_points'], d):
                close(y - x, z, f'change/{name}/{k}')
        for r in (left, right):
            for x, y, z in zip(*(r[k]['seed_points'] for k in (*ARMS, contrast))):
                close(x - y, z, f'{name}/{contrast}')

    for step in STEPS:
        for dose in DOSES:
            for a in ALPHAS:
                base = f'{a}/{dose}'
                for arm in ARMS:
                    def points(metric):
                        return e[step][f'{base}/{metric}'][arm]['seed_points']
                    for name in ('flip', 'harm', 'correction', 'net'):
                        for all_, *roles in zip(points(name), *(points(f'{name}/{r}') for r in ROLES)):
                            close(all_, statistics.mean(roles), f'{step}/{base}/{arm}/{name}')
                    for r in ('', *(f'/{g}' for g in ROLES)):
                        den = 3 * n if not r else n
                        for flip, harm, good, net in zip(*(points(x+r) for x in ('flip','harm','correction','net'))):
                            close(flip, harm+good, 'Bidirectional flips')
                            close(net, harm-good, 'Net mistakes')
                            for v in (flip, harm, good, net):
                                close(v * den, round(v * den), 'Request count')
                    for r in ROLES:
                        for c, p, d, net in zip(*(points(f'{x}/{r}') for x in ('clean','perturbed','change','net'))):
                            close(p-c, d, 'Operating point delta')
                            close(d, net if r == 'real' else -net, 'Operating point error direction')

    ex = e['3060']['0.05/phase_0.125/flip'][contrast]
    lo, hi = ex['seed_and_ancestor_ci95']
    expected = dict(point=ex['point'], ci95=[lo, hi], meaningful_boundary=.03,
                    excess_supported=lo>0, meaningful_confirmed=lo>=.03, meaningful_excluded=hi<.03)
    if result['primary_decision'] != expected or ex['valid_draws'] != draws:
        raise ValueError('Primary decision or valid draws differ')
    return dict(registered_seed_pairs=len(seeds), requested_ancestors=n, checked_estimates=checked,
                bootstrap_draws=draws, zero_dose_replays=len(zero), worst_zero_dose_delta=max(zero.values()),
                primary_decision=expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('micro', type=Path)
    p.add_argument('clean', type=Path)
    p.add_argument('features_audit', type=Path)
    p.add_argument('v3', type=Path)
    a = p.parse_args()
    print(json.dumps(verify(*(read(f) for f in (a.micro, a.clean, a.features_audit, a.v3))), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
