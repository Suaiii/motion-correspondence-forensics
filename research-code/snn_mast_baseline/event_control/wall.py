"""Reconcile GPU-lock intervals across the two model queues, without billing inference."""
from datetime import datetime, timezone
import json

from material import ROOT, check, free, pin, read, sha, snapshot
from paired import MODELS, SEEDS, TRAIN, VIEWS


def intervals(folder):
    log = folder/'events.jsonl'
    events = [json.loads(row) for row in log.read_bytes().splitlines()]
    active = None
    records = []
    for event in events:
        e = event['event']
        if e == 'gpu_granted':
            check(active is None, 'duplicate grant')
            active = event
        elif e in ('finished','complete'):
            check(active and active['pid']==event['pid'], 'mismatched run')
            phase = event.get('phase',event.get('stage'))
            check(phase==active['phase'] and active['unix']<=event['unix'], 'mismatched interval')
            records.append((active['unix'],event['unix'],phase,active['wait_s']))
            active = None
    check(active is None, 'unaccounted interval')
    return records,sha(log)


def utc(stamp):
    return datetime.fromtimestamp(stamp,timezone.utc).isoformat(timespec='seconds')


def summarize(values):
    order = sorted(values)
    check(all(a[1]<=b[0] for a,b in zip(order,order[1:])), 'simultaneous GPU jobs')
    total = sum(v[1]-v[0] for v in order)
    span = order[-1][1]-order[0][0]
    return dict(n=len(order),start=utc(order[0][0]),end=utc(order[-1][1]),
                span_s=span,inside_s=total,between_s=span-total,
                wait_s=sum(v[3] for v in order),max_wait_s=max(v[3] for v in order))


def main():
    free(ROOT)
    review=ROOT/'control'
    health=read(review/'health.json')
    check(health['verified'] and read(TRAIN/'control-masks.json')['verified'], 'all jobs complete')
    records, hashes = {'main':[], 'dense':[], 'masks':[]}, {}
    for seed in SEEDS:
        for arm in MODELS:
            for name in ('train','masks'):
                key = f'{name}/seed{seed}/{arm}'
                values, hashes[key] = intervals(ROOT/key)
                target = name if name=='masks' else ('dense' if arm=='AN' else 'main')
                expected = ['train',*VIEWS] if target=='main' else [name]
                check(sorted(v[2] for v in values)==sorted(expected),'unexpected schedule '+key)
                records[target].extend(values)
    records['models'] = records['main']+records['dense']
    records['all'] = records['models']+records['masks']
    result = {k:summarize(a) for k,a in records.items()}
    for k,buckets in [('main',['primary','continuous']),('dense',['dense']),
                      ('models',['primary','continuous','dense'])]:
        for t in ('train_s','predict_s'):
            result[k][t] = sum(health['totals'][b][t] for b in buckets)
        other = result[k]['inside_s']-result[k]['train_s']-result[k]['predict_s']
        check(other >= 0,'negative overhead')
        result[k]['other_inside_s'] = other
    pin(review/'wall.json',dict(verified=True,commit=snapshot()['commit'],logs=hashes,
        health=sha(review/'health.json'),masks=sha(TRAIN/'control-masks.json'),periods=result,
        scope='GPU grant to finished/complete log, UTC. Wait overlaps gaps. Includes no independent '
              'feature or evaluator intervals. Gaps need not be idle; not a billing record.'))
    print(result)


if __name__ == '__main__':
    main()
