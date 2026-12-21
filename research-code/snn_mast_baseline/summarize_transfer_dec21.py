"""Export operating points for the original, modified and linear heads."""
from pathlib import Path
from statistics import mean
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2] / 'research/records/2026-12-20-transfer'
DIR = ('H_to_W', 'W_to_H', 'macro')
KEY = ('fpr', 'seen', 'held', 'equal5_held')


def table():
    replay = json.loads((ROOT/'REPLAY_20261221.json').read_text())
    def read(name):
        data = (ROOT/name).read_bytes()
        expected, = [s for k,s in replay['receipts'].items() if k.endswith('/'+name)]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Unexpected input version: {name}')
        return json.loads(data)
    rr = read('result.json')['results']
    events = read('input_result.json')['metrics']
    levels = replay['transfer']['levels']
    def extract(r):
        return [r[k] for k in KEY]
    def group(arch, method, view, source, rows, count):
        avg = [mean(x) for x in zip(*rows)]
        for direction, values in zip(DIR, [*rows,avg]):
            assert len(values)==4 and all(0<=v<=1 for v in values)
            yield [arch,method,view,direction,989,400,count,source,*[f'{100*v:.6f}' for v in values]]
    for arm in ('i1d1','i1d0'):
        for m in ('original','conditional','center','residual','ensemble14'):
            rows = [extract(rr[f'{arm}/{s}'][m]) for s in 'HW']
            if m=='original':
                assert all(abs(x-y)<1e-12 for i,d in enumerate(DIR[:2]) for x,y in zip(rows[i],extract(levels[arm+'_O'][d])))
            yield from group(arm,m,'original','result.json',rows,1 if m=='ensemble14' else 14)
        rows = [extract(levels[arm+'_N'][d]) for d in DIR[:2]]
        yield from group(arm,'neighborhood','original','REPLAY_20261221.json',rows,14)
    for view in ('original','crf23','crf32'):
        for method in ('amplitude','event','continuous','sync','permuted'):
            rows = [[events[src][view][method][k] for k in ('fpr','seen','held','equal5')] for src in 'HW']
            yield from group('linear',method,view,'input_result.json',rows,1)


if __name__ == '__main__':
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['architecture','method','view','train_to_unseen','dev_groups','calibration_real',
                     'scores_per_clip_per_direction','receipt',*(k+'_pct' for k in KEY)])
    writer.writerows(table())
