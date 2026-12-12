"""Recalculate R-016 LIF controls and the release decision from sealed CPU artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np

from verify_r016_overnight_training import digest, read, require


SEEDS = ('17', '29', '43')
DOSES = ('phase_0.125', 'noise_0.125')
ALPHAS = ('0.05', '0.01')
MODES = ('output', 'reset', 'joint')


def audit(config, stage):
    cfg = read(config)
    v3_path = config.with_name(cfg['v3_config'])
    require(digest(v3_path) == cfg['v3_config_sha256'], 'v3 configuration hash')
    v3 = read(v3_path)
    e2_path = v3_path.with_name(v3['e2_config'])
    require(digest(e2_path) == v3['e2_config_sha256'], 'E2 configuration hash')
    e2 = read(e2_path)
    frozen_run = Path(e2['frozen_run'])
    frozen_summary = frozen_run / 'final_summary.json'
    require(digest(frozen_summary) == e2['frozen_summary_sha256'], 'Frozen model summary hash')
    frozen_heads = read(frozen_summary)['per_seed']
    root = Path(cfg['output'])
    if stage == 'lif_confirmation':
        require(audit(config, 'old_holdout')['release_independent_confirmation'], 'Confirmation was not released')
    base = root / stage
    summary_path = base / 'lif_summary.json'
    summary = read(summary_path)
    feature_path = base / 'features_receipt.json'
    feature = read(feature_path)
    n = feature['n']
    expected_n = {'old_pilot': 12, 'old_holdout': 100, 'lif_confirmation': cfg['cohorts']['lif_confirmation']['groups']}
    require(n == expected_n[stage] and feature['group'] == stage and feature['dose_admission'] is True
            and feature['config_sha256'] == digest(config)
            and digest(feature_path) == summary['feature_receipt_sha256'], 'LIF feature receipt identity')
    detail_path = base / 'lif_detail.json'
    require(digest(detail_path) == summary['detail_sha256'], 'LIF detail hash')
    detail = read(detail_path)
    labels = np.asarray(detail['labels'])
    require(labels.shape == (n * 3,) and np.array_equal(labels.reshape(n, 3), np.tile([0, 1, 1], (n, 1))), 'Ancestor and role layout')
    require(set(detail['per_seed']) == set(detail['cuts']) == set(summary['weights']) == set(SEEDS), 'Historical seeds')
    for seed in SEEDS:
        frozen = frozen_heads[seed]['i1d1']['918']['receipt']
        checkpoint = frozen_run / 'curves' / f'seed{seed}' / 'i1d1' / 'update918' / 'checkpoint.pt'
        require(frozen['code_commit'] == e2['frozen_commit']
                and digest(checkpoint) == frozen['checkpoint_sha256'] == summary['weights'][seed],
                f'{seed}: fixed-weight provenance')
    controls = detail['controls']
    require(summary['controls'] == controls and controls['empty'] == controls['last_reset'] == 0
            and 0 <= controls['natural'] <= v3['zero_tolerance'] and summary['zero']['passed'] is True, 'LIF negative controls')
    archive = None
    if stage in ('old_pilot', 'old_holdout'):
        p = Path(cfg[stage]['path'])
        require(digest(p) == cfg[stage]['sha256'], f'{stage}: historical artifact changed')
        archive = read(p)
        require(np.array_equal(labels, [r['label'] for r in archive['rows']]), 'Historical row labels')

    def scores(x):
        s = np.asarray(x, dtype=float)
        require(s.shape == labels.shape and np.isfinite(s).all(), 'Invalid logit shape or value')
        return s

    def same(x, y):
        return np.allclose(x, y, atol=1e-12, rtol=0)

    rng = np.random.default_rng(cfg['bootstrap_seed'])
    weights = rng.multinomial(n, np.full(n, 1/n), size=cfg['bootstrap_draws'])
    result = {}
    for dose in DOSES:
        for alpha in ALPHAS:
            cell = f'{dose}/{alpha}'
            recorded = summary['results'][cell]
            total_near, total_matched = 0, 0
            contrasts = {m: [] for m in MODES}
            for seed in SEEDS:
                row = detail['per_seed'][seed][dose]
                cut = detail['cuts'][seed][alpha]
                clean, perturbed = scores(row['zero']), scores(row['original'])
                require(np.isfinite(cut), 'Nonfinite threshold')
                if archive:
                    frozen = archive['archive'][seed]['i1d1']['cuts'][alpha]
                    original = archive['scores'][seed]['i1d1']
                    require(cut == frozen and np.max(np.abs(clean - scores(original['zero']))) <= v3['zero_tolerance']
                            and np.max(np.abs(perturbed - scores(original[dose]))) <= v3['zero_tolerance'], 'Historical cutoff or logits differ')
                clean_wrong = (clean > cut) != labels
                changed = (perturbed > cut) != (clean > cut)
                if stage == 'old_holdout' and (dose, alpha) == ('phase_0.125', '0.05'):
                    require(changed.sum() == dict(zip(SEEDS, (10, 3, 14)))[seed], 'Historical SNN flip count')
                require(recorded['per_seed'][seed]['original']['flip'] == int(changed.sum()), 'Unmodified flip count mismatch')
                require(len(row['coverage']) == n*3, 'Match coverage row count')
                for cover in row['coverage']:
                    near, far, matched = (cover[k] for k in ('near', 'far', 'matched'))
                    require(0 <= matched <= min(near, far) and cover['unmatched_near'] == near - matched, 'Impossible match coverage')
                    total_near += near
                    total_matched += matched
                for m in MODES:
                    errors = []
                    for scope in ('near', 'far'):
                        scenario = f'{scope}_{m}'
                        wrong = (scores(row['interventions'][scenario]['score']) > cut) != labels
                        counts = recorded['per_seed'][seed][scenario]
                        harm = int((wrong & ~clean_wrong).sum())
                        correction = int((~wrong & clean_wrong).sum())
                        require(counts['net'] == harm - correction and counts['harm'] == harm
                                and counts['correction'] == correction and counts['flip'] == harm + correction,
                                f'{cell}/{seed}/{scenario}: error counts differ')
                        errors.append(wrong.astype(float))
                    contrasts[m].append((errors[0] - errors[1]).reshape(n, 3).mean(axis=1))
            require((recorded['coverage']['near'], recorded['coverage']['matched']) == (total_near, total_matched), f'{cell}: coverage totals differ')
            verified = {}
            for m, data in contrasts.items():
                per_ancestor = np.mean(data, axis=0)
                actual = dict(point_pp=float(100*per_ancestor.mean()), ci95_pp=(100*np.quantile(weights @ per_ancestor/n, [.025, .975])).tolist())
                claimed = recorded['near_minus_far'][m]['net']
                require(same(actual['point_pp'], claimed['point_pp']) and same(actual['ci95_pp'], claimed['ci95_pp']), f'{cell}/{m}: net contrast or interval')
                verified[m] = actual
            result[cell] = dict(near=total_near, matched=total_matched, net_pp=verified)
    main = result['phase_0.125/0.05']
    # Use the checked stored values for an exact gate at the registered boundaries.
    q = summary['results']['phase_0.125/0.05']['near_minus_far']['joint']['net']
    coverage = main['matched'] / main['near'] if main['near'] else 0.
    release = (main['near'] > 0 and coverage >= cfg['lif_min_matched_event_fraction'] and q['point_pp'] <= -cfg['lif_support_pp'] and q['ci95_pp'][1] < 0)
    require(release == summary['release_independent_confirmation'], 'Wrong confirmation decision')
    if stage == 'old_holdout' and not release:
        unopened = root / 'lif_confirmation'
        require(not unopened.exists() or not any(unopened.iterdir()), 'Confirmation accessed despite failing release')
    return dict(stage=stage, groups=n, analysis_commit=summary['analysis_commit'], summary_sha256=digest(summary_path),
                detail_sha256=digest(detail_path), feature_receipt_sha256=digest(feature_path), controls=controls,
                bootstrap_draws=cfg['bootstrap_draws'], main_coverage=coverage, results=result,
                release_independent_confirmation=release)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('--stage', choices=('old_pilot', 'old_holdout', 'lif_confirmation'), default='old_holdout')
    a = p.parse_args()
    print(json.dumps(audit(a.config, a.stage), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
