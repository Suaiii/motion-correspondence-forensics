"""Reproduce paired B4-D references using only committed receipts, no inference."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
B = HERE.parents[1] / 'optimization-b'
SEEDS = (101, 103, 107)
ARMS = ('i1d1', 'i1d0')
ROLES = {'H': 'hunyuan', 'W': 'wan'}
CLOUD = json.loads((HERE.parent/'ROUND_TRANSFER_20261215.json').read_text())['read_only']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    receipt = B/'B4_RECEIPT.json'
    assert sha(receipt) == CLOUD['b4_receipt_sha256']
    models = json.loads(receipt.read_text())['models']
    out = dict(seeds=SEEDS, regime='D', view='original', rates='fraction', B4_receipt=sha(receipt),
               endpoints={}, panels={})
    for seed in SEEDS:
        for direction in ROLES:
            for arm in ARMS:
                key = f'{seed}-{direction}-{arm}-D'
                row = models[key]
                assert (row['steps'], row['visits'], row['short_visits']) == (612, 38560, 0)
                assert row['config_sha256'] == CLOUD['b4_config_sha256']
                out['endpoints'][key] = {f: row[f] for f in (
                    'initial_sha256', 'order', 'lr', 'receipt_sha256', 'checkpoint_sha256', 'scores_sha256')}
    for n in (989, 993):
        csvpath = B/f'B4_{n}_PER_SEED.csv'
        values = {}
        with csvpath.open() as fp:
            for r in csv.DictReader(fp):
                if r['family'] == 'cells' and int(r['seed']) in SEEDS:
                    key = (r['condition'], int(r['seed']), r['metric'])
                    assert key not in values
                    values[key] = float(r['value'])
        panel = dict(csv_sha256=sha(csvpath), cells={}, means={})
        for arm in ARMS:
            for d, seen in ROLES.items():
                held = ROLES['W' if d == 'H' else 'H']
                for seed in SEEDS:
                    def get(metric):
                        return values[f'{d}|{arm}|D|original', seed, '0.05|'+metric]
                    row = dict(fpr=get('fixed|real'), seen=get('fixed|'+seen),
                               held=get('fixed|'+held), held_equal_fpr=get('matched|'+held),
                               held_auroc=get('auroc|'+held))
                    for k in ('fpr', 'seen', 'held'):
                        assert abs(row[k]*n-round(row[k]*n)) < 1e-7
                    panel['cells'][f'{seed}-{d}-{arm}-D'] = row
            cells = [r for k,r in panel['cells'].items() if k.endswith(f'-{arm}-D')]
            assert len(cells) == 6
            panel['means'][arm] = {m: mean(r[m] for r in cells) for m in cells[0]}
        out['panels'][str(n)] = panel
    return out


if __name__ == '__main__':
    print(json.dumps(build(), indent=2, allow_nan=False))
