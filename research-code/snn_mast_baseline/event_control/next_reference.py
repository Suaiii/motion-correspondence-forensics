"""Diagnostic operating points on frozen scores; run on the archive host, piping config on stdin."""
import hashlib
import json
import pickletools
import sys
import zipfile
from pathlib import Path

import numpy as np


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_scores(root, bundle):
    src = root / 'snn_event_20261225_v1'
    prev = root / 'snn_event_match_20261226_v1'
    key = bundle['config']['model']

    def sealed(path, name):
        dig = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                dig.update(block)
        check(dig.hexdigest() == bundle['seals'][name], name)
        return path

    with sealed(src/'data/cohort.jsonl', 'cohort').open() as f:
        rows = [json.loads(line) for line in f]
    by_id = {r['sample_id']: r for r in rows}
    check(len(rows) == len(by_id) == 23557 and
          all(r['ancestor_id'] == r['sample_id'] for r in rows), 'cohort')
    with np.load(sealed(prev/'balance1/scores.npz', 'balance1'), allow_pickle=False) as z:
        ids, cids = z['ids'].tolist(), z['cids'].tolist()
        clean, crf = z[key+'_clean'], z[key+'_crf32']
    check(set(ids) == set(by_id) and len(ids) == 23557 and
          len(cids) == len(set(cids)) == 10544, 'id set')
    with np.load(sealed(src/'eval/refs/refs.npz', 'refs'), allow_pickle=False) as z:
        sem = dict(zip(z['sample_id'], z['semantic_logit'], strict=True))
    check(set(sem) == set(by_id), 'semantic ids')
    with zipfile.ZipFile(sealed(src/'data/crf32.pt', 'crf32')) as z:
        names = [s for _, s, _ in pickletools.genops(z.read('archive/data.pkl'))
                 if isinstance(s, str) and s in by_id]
        check(names[::2] == names[1::2] == cids, 'transcode order')
        x = np.frombuffer(z.read('archive/data/1'), dtype='<f4').reshape(len(cids), 512)
    mu, sd, w = map(np.asarray, bundle['semantic'])
    sc = np.sum((x-mu)/sd*w[:-1], axis=1) + w[-1]
    return by_id, {'clean': (ids, clean, np.array([sem[i] for i in ids])),
                   'crf32': (cids, crf, sc)}


def report(a, groups, cfg, cal, ref):
    names = cfg['sources'] + [cfg['extra']]
    real = np.sort(a[groups == cfg['real']])
    fake = {k: a[groups == k] for k in names}
    check(np.isfinite(a).all() and len(real) == 2000 and
          sum(len(fake[k]) for k in names[:-1]) == 6876, 'denominator')

    def aggregate(vals):
        return {'nine': float(np.mean([vals[k] for k in names[:-1]])),
                'ten': float(np.mean(list(vals.values()))), 'by_source': vals}

    def evaluate(t):
        return dict(fpr=float(np.mean(real > t)), **aggregate(
            {k: float(np.mean(v > t)) for k, v in fake.items()}))

    auc = aggregate({k: float(np.mean((np.searchsorted(real, v, 'left') +
                                       np.searchsorted(real, v, 'right')) / (2*len(real))))
                     for k, v in fake.items()})
    frozen = {}
    for rank in cfg['calibration_ranks']:
        pt = evaluate(np.sort(cal)[-rank])
        suffix = '1' if rank == 11 else ''
        for value, expected in [(pt['nine'], ref['recall'+suffix]),
                                (pt['fpr'], ref['fpr'+suffix]), (auc['nine'], ref['auc'])]:
            check(abs(value-expected) < 1e-10, 'prior metric')
        frozen[str(rank)] = pt
    diagnostic = {str(p): evaluate(real[-1-int(len(real)*p/100)])
                  for p in cfg['diagnostic_fpr_percent']}
    return dict(auc=auc, frozen=frozen, diagnostic=diagnostic,
                n={k: len(v) for k, v in fake.items()})


def make_bundle():
    base = Path(__file__).resolve().parents[3]/'research/records'
    prev = base/'2026-12-26-snn-event-match'
    config = json.loads((base/'2026-12-26-snn-event-next/reference.json').read_bytes())
    model = config['model']
    temporal = json.loads((prev/'balance1/summary.json').read_bytes())[model]
    fusion = json.loads((prev/'balance1/fused.json').read_bytes())[model]
    return dict(config=config, seals=json.loads((prev/'recheck1/receipt.json').read_bytes())['inputs'],
                semantic=json.loads((prev/'inference/trace_v1.json').read_bytes())['semantic'],
                refs={'temporal': temporal, 'fusion': fusion})


def run(root, bundle):
    rows, data = load_scores(root, bundle)
    cfg = bundle['config']
    ids, temporal, semantic = data['clean']
    cal = [j for j, i in enumerate(ids) if rows[i]['split'] == 'calibration']
    check(len(cal) == 1000 and all(rows[ids[i]]['label'] == 0 for i in cal), 'calibration')
    tc, sc = temporal[cal], semantic[cal]

    def fuse(t, s):
        return ((t-tc.mean())/tc.std() + (s-sc.mean())/sc.std())/2

    out = {}
    for view, (idx, t, s) in data.items():
        mask = np.array([rows[i]['split'] == 'development_test' for i in idx])
        g = np.array([rows[i]['generator'] or rows[i]['real_source'] for i in idx])[mask]
        check(all((rows[i]['label'] == 0) == (group == cfg['real'])
                  for i, group in zip(np.array(idx)[mask], g, strict=True)), 'labels')
        out[view] = {name: report(x[mask], g, cfg, c, bundle['refs'][name][view])
                     for name, x, c in [('temporal', t, tc), ('fusion', fuse(t, s), fuse(tc, sc))]}
    return dict(results=out, inputs=bundle['seals'], protocol=cfg, numpy=np.__version__)


if __name__ == '__main__':
    if sys.argv[1] == 'bundle':
        print(json.dumps(make_bundle(), separators=(',', ':')))
    else:
        print(json.dumps(run(Path(sys.argv[1]), json.load(sys.stdin)), indent=2, allow_nan=False))
