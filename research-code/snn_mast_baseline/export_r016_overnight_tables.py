"""Export research tables from aggregate R-016 summaries; never read clip-level predictions."""
import argparse
import csv
import json
from pathlib import Path


STEPS = (918, 3060)
ARMS = ('i1d1', 'i1d0')
ROLES = ('real', 'HunyuanVideo', 'Wan2.1')
VIEWS = ('phase_0.125', 'noise_0.125')
ALPHAS = ('0.05', '0.01')


def read(path):
    return json.loads(path.read_text())


def write(path, fields, rows):
    with path.open('x', newline='') as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        out.writerows(rows)


def clean_rows(clean):
    for seed, pair in clean['matrix'].items():
        for arm in ARMS:
            x = pair[arm]
            for step in STEPS:
                receipt = x['checkpoints'].get(str(step))
                row = dict(seed=seed, arm=arm, step=step, sealed=bool(receipt), arm_complete=bool(x['completion']))
                if receipt is None:
                    yield row
                    continue
                for a in ALPHAS:
                    t = receipt['thresholds'][a]
                    yield dict(**row, target_fpr=a, cal_fpr=t['calibration_fpr'], observed_fpr=t['fpr'],
                               recall_hunyuan=t['recall']['HunyuanVideo'], recall_wan=t['recall']['Wan2.1'],
                               auroc_macro=receipt['auroc']['macro'], auroc_hunyuan=receipt['auroc']['HunyuanVideo'],
                               auroc_wan=receipt['auroc']['Wan2.1'], train_auroc=receipt['train_auroc'],
                               videos_per_second=receipt['videos_per_second'], train_seconds=receipt['train_seconds'],
                               peak_allocated_bytes=receipt['peak_allocated_bytes'])


def micro_rows(micro):
    for step in STEPS:
        table = micro['estimates'][str(step)]
        for alpha in ALPHAS:
            for view in VIEWS:
                pre = f'{alpha}/{view}/'
                for name, arms in table.items():
                    if not name.startswith(pre):
                        continue
                    for arm, points in arms.items():
                        x = points['seed_points']
                        for seed, point in zip(micro['paired_seeds'], x, strict=True):
                            yield dict(step=step, target_fpr=alpha, dose=view, metric=name[len(pre):], arm=arm,
                                       seed=seed, rate=point)


def lif_rows(group, summary):
    for workpoint, estimates in summary['results'].items():
        for mechanism, values in estimates['near_minus_far'].items():
            for metric, x in values.items():
                if metric.startswith('positive_role_'):
                    metric = ('observed_fpr', 'recall_hunyuan', 'recall_wan')[int(metric[-1])]
                low, high = x['ci95_pp']
                yield dict(group=group, workpoint=workpoint, mechanism=mechanism, metric=metric, difference_pp=x['point_pp'],
                           ci95_low_pp=low, ci95_high_pp=high, matched_events=estimates['coverage']['matched'],
                           near_events=estimates['coverage']['near'])


LIF_COUNTS = ('flip', 'harm', 'correction', 'net', 'saved', 'introduced', 'lost_correction')
LIF_SCENARIOS = ('original', 'near_output', 'far_output', 'near_reset', 'far_reset', 'near_joint', 'far_joint')
LIF_DRIFT = ('fusion', 'block1', 'readout', 'logit_iqr')


def lif_counts_rows(group, summary, groups):
    if groups < 1:
        raise ValueError(f'{group}: missing ancestor denominator')
    requests = 3 * groups
    for workpoint, estimates in summary['results'].items():
        dose, alpha = workpoint.split('/')
        for seed, scenarios in estimates['per_seed'].items():
            if set(scenarios) != set(LIF_SCENARIOS):
                raise ValueError(f'{group}/{workpoint}/{seed}: missing intervention or control')
            for scenario in LIF_SCENARIOS:
                x = scenarios[scenario]
                counts = {k: x[k] for k in LIF_COUNTS}
                fpr, h, w = x['positive_by_role']
                if (counts['flip'] != counts['harm'] + counts['correction']
                        or counts['net'] != counts['harm'] - counts['correction']
                        or not 0 <= counts['lost_correction'] <= counts['introduced']
                        or not all(0 <= counts[k] <= requests for k in LIF_COUNTS if k != 'net')
                        or not all(0 <= n <= groups for n in (fpr, h, w))):
                    raise ValueError(f'{group}/{workpoint}/{seed}/{scenario}: inconsistent counts')
                yield dict(group=group, dose=dose, target_fpr=alpha, seed=seed, scenario=scenario, requests=requests,
                           ancestors=groups, **counts, observed_fpr=fpr / groups, recall_hunyuan=h / groups,
                           recall_wan=w / groups, **{f'median_{k}_drift': x.get('median_drift', {}).get(k) for k in LIF_DRIFT})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('assay', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    clean = read(a.assay / 'clean-summary.json')
    a.out.mkdir(exist_ok=False)
    write(a.out / 'training.csv', ('seed','arm','step','sealed','arm_complete','target_fpr','cal_fpr','observed_fpr',
          'recall_hunyuan','recall_wan','auroc_macro','auroc_hunyuan','auroc_wan','train_auroc','videos_per_second',
          'train_seconds','peak_allocated_bytes'), clean_rows(clean))
    if (a.assay / 'micro-summary.json').is_file():
        micro = read(a.assay / 'micro-summary.json')
        if micro['paired_seeds'] != clean['paired_seeds']:
            raise ValueError('Clean and microdose summaries describe different finished seed pairs')
        if 'estimates' in micro:
            write(a.out / 'microdose_by_seed.csv', ('step','target_fpr','dose','metric','arm','seed','rate'), micro_rows(micro))
    lif = [(name, read(a.assay / name / 'lif_summary.json'), read(a.assay / name / 'features_receipt.json')['n'])
           for name in ('old_pilot', 'old_holdout', 'lif_confirmation')
           if (a.assay / name / 'lif_summary.json').is_file()]
    if lif:
        write(a.out / 'lif_near_minus_far.csv', ('group','workpoint','mechanism','metric','difference_pp','ci95_low_pp',
              'ci95_high_pp','matched_events','near_events'), (r for n,s,_ in lif for r in lif_rows(n,s)))
        write(a.out / 'lif_interventions_by_seed.csv',
              ('group','dose','target_fpr','seed','scenario','requests','ancestors', *LIF_COUNTS, 'observed_fpr',
               'recall_hunyuan','recall_wan', *(f'median_{k}_drift' for k in LIF_DRIFT)),
              (r for name,summary,groups in lif for r in lif_counts_rows(name,summary,groups)))


if __name__ == '__main__':
    main()
