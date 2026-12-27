"""Independent K400 validation paired FPR counts; aggregate output only."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist
import json
import math

RUN = Path('/root/autodl-tmp/cvpr27/runs')
R = RUN/'snn_event_next_20261226_v1/real'
PACKAGE = RUN/'snn_event_match_20261226_v1/inference/trace_v1.json'
VIEWS = ('clean','crf32')
HEADS = ('temporal','semantic','fusion')

def check(ok,k):
    if not ok:
        raise ValueError(k)

def digest(file):
    return sha256(file.read_bytes()).hexdigest()

def rows(file):
    with file.open() as f:
        items = [json.loads(r) for r in f]
    result = {x['sample_id']:x for x in items}
    check(len(items)==len(result)==2000, 'exact 2,000 distinct sample IDs')
    return result

def wilson(k,n):
    # Solve (k-n*p)^2 = z^2 n*p(1-p) for p.
    z2 = NormalDist().inv_cdf(.975)**2
    a, b = n*(n+z2), n*(2*k+z2)
    t = math.sqrt(b*b-4*a*k*k)
    return [(b-t)/(2*a),(b+t)/(2*a)]

def reconstruct():
    check(digest(PACKAGE)=='9ecb6b97331a4824a78b290d4c6c47c8c57b352e6329b44fcc65b9464a5f3894','frozen package')
    cuts = json.loads(PACKAGE.read_bytes())['cuts']
    check(digest(R/'diagnose.jsonl')=='c47e6d6974cd5243a4ba07be805d8673ee793a9cad3ce8818bd53bc3b94c0927','diagnostic split')
    check(digest(R/'render32/results.jsonl')=='65cbbd592ebac0bc2e1f99f63f710a51bfa07825d486fc4907b96184db5a5f74','renders')
    raw,crf = rows(R/'diagnose.jsonl'), rows(R/'render32/results.jsonl')
    ids = sorted(raw)
    sv = {v:rows(R/(v+'.scores.jsonl')) for v in VIEWS}
    check(all(set(data)==set(ids) for data in [crf,*sv.values()]), 'same IDs')
    for i in ids:
        check(raw[i]['expected_sha256']==crf[i]['original']==sv['clean'][i]['sha256'] and
              crf[i]['sha256']==sv['crf32'][i]['sha256'], 'view identity')
        check(all(math.isfinite(sv[v][i][h]) for v in VIEWS for h in HEADS), 'scores finite')
    result = {}
    for h in HEADS:
        result[h] = {}
        for p,cut in zip(('5','1'),cuts[h],strict=True):
            flags = [{i for i in ids if sv[v][i][h]>cut} for v in VIEWS]
            a,b = flags
            n = len(ids)
            item = dict(threshold=cut, fp_both=len(a&b), fp_neither=n-len(a|b),
                        added=len(b-a),corrected=len(a-b),delta=(len(b)-len(a))/n)
            for v,group in zip(VIEWS,flags,strict=True):
                k = len(group)
                item[v] = dict(fp=k,fpr=k/n,ci=wilson(k,n),ties=sum(sv[v][i][h]==cut for i in ids))
            result[h][p] = item
    return result

def compare_main(independent):
    source = json.loads((R/'results.json').read_bytes())
    issues = []
    for pct in ('5','1'):
        for head in HEADS:
            actual = independent[head][pct]
            recorded = source['results'][pct][head]
            for left,right in (('threshold','cut'),('added','new'),
                               ('corrected','corrected'),('fp_both','both'),
                               ('fp_neither','neither')):
                if actual[left] != recorded[right]:
                    issues.append(f'{pct}/{head}/{left}')
            for view in VIEWS:
                if actual[view]['fp'] != recorded[view]['fp']:
                    issues.append(f'{pct}/{head}/{view}/fp')
                if recorded[view]['n'] != 2000:
                    issues.append(f'{pct}/{head}/{view}/n')
                if abs(actual[view]['fpr']-recorded[view]['fpr']) > 1e-15:
                    issues.append(f'{pct}/{head}/{view}/fpr')
                if max(abs(a-b) for a,b in zip(actual[view]['ci'],
                                                recorded[view]['wilson'])) > 1e-13:
                    issues.append(f'{pct}/{head}/{view}/wilson')
    return {'matched_all_counts_thresholds_fpr_and_wilson':not issues,
            'tolerance_wilson_abs':1e-13,'issues':issues}

def audit():
    independent = reconstruct()
    return {
        'cohort':{'n_real_videos':2000,'views':list(VIEWS),'heads':list(HEADS)},
        'scope':('Kinetics-400 validation real videos only; does not measure fake recall, '
                 'generator transfer, platform propagation, or SNN-vs-ANN causal effects.'),
        'limitations':[
            'The 2,000 videos are a diagnostic development sample, not a locked final test set.',
            'Official train/validation annotation IDs were checked; this review did not independently '
            'decode videos, repeat rejected timeline checks, verify archive transport, or inspect upstream encoder history.',
            'Paired Wilson intervals shown per view are binomial intervals; they are not paired intervals for the clean-to-CRF32 change.'],
        'frozen_thresholds_and_scores_sha256':{name:digest(R/name) for name in
                  ('clean.scores.jsonl','crf32.scores.jsonl','results.json')},
        'independent_reconstruction':independent,
        'comparison_to_main_results':compare_main(independent)}

if __name__ == '__main__':
    print(json.dumps(audit(),sort_keys=True,allow_nan=False))
