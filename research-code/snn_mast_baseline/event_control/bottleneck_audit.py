"""Independent, read-only accounting on frozen logits. Input: server runs/ and JSON on stdin."""
import hashlib
import json
from pathlib import Path
import sys

if __name__ != '__main__' or sys.argv[1:] != ['bundle']:
    import numpy as np


SOURCES = 'Crafter Gen2 HotShot Lavie ModelScope MoonValley MorphStudio Show_1 Sora'.split()
REAL = 'kinetics400'
VIEWS = ('clean', 'crf32')
PREVIOUS = 'snn_event_match_20261226_v1'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verified(path, digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, str(path))
    return path


class Panel:
    def __init__(self, runs):
        p = verified(runs/'snn_event_20261225_v1/data/cohort.jsonl',
                     '74df3baff96710ecbb854f91783b0aa9fa54c86dd18ab299af162fe3a3a0628f')
        items = [json.loads(s) for s in p.read_text().splitlines()]
        meta = {r['sample_id']: r for r in items}
        require(len(meta) == len(items) == 23557 and all(r['ancestor_id'] == i for i, r in meta.items()), 'roster')
        self.cal = [i for i, r in meta.items() if r['split'] == 'calibration']
        self.dev = [i for i, r in meta.items() if r['split'] == 'development_test'
                    and (r['generator'] in SOURCES or r['real_source'] == REAL)]
        require(len(self.cal) == 1000 and not any(meta[i]['label'] for i in self.cal), 'calibration')
        self.group = np.array([meta[i]['generator'] or meta[i]['real_source'] for i in self.dev])
        self.fake = self.group != REAL
        require(len(self.dev) == 8876 and self.fake.sum() == 6876 and
                np.array_equal(self.fake, [meta[i]['label'] for i in self.dev]), 'panel')
        inv = runs/'snn_event_next_20261226_v1/p0/inventory1'
        seal = verified(inv/'receipt.json', '509061ccb922b73b01fd2953d2380a010fc833944cb0504b15804f218a49b027')
        records = json.loads(verified(inv/'subjects.json', json.loads(seal.read_bytes())['files']['subjects']).read_bytes())
        motion = {r['id']: r for r in records}
        require(len(motion) == len(records) and set(motion) == set(self.dev) and
                np.array_equal(self.group, [motion[i]['name'] for i in self.dev]), 'motion roster')
        self.bins = np.array([motion[i]['bin'] for i in self.dev])
        self.low = (self.bins == 0) & ~self.fake
        low_raw = np.array([motion[i]['motion'] <= 0.008383216429501772 for i in self.dev]) & ~self.fake
        require(self.low.sum() == 200 and np.array_equal(self.low, low_raw), 'low-motion truth')

    def counts(self, mask):
        return [int(np.sum(mask & k)) for k in (self.fake, ~self.fake)]

    def align(self, keys, values, subset):
        require(values.shape == (len(keys),) and np.isfinite(values).all(), 'score shape')
        positions = dict(zip(keys.tolist(), values, strict=True))
        require(len(keys) == len(positions), 'duplicate score ID')
        return np.array([positions[i] for i in subset])


def prior_bundle():
    root = Path(__file__).resolve().parents[3]/'research/records/2026-12-26-snn-event-match'
    bundle = {}
    for batch, keys in [('balance1', ['D_trace_rare', 'F_trace_rare', 'D_count_uniform']),
                        ('polarity1', ['D_only', 'A_only', 'F_only', 'D_join', 'A_join']),
                        ('factor1', ['D17_rate', 'D17_count'])]:
        seals = json.loads((root/batch/'receipt.json').read_bytes())['files']
        summary = json.loads(verified(root/batch/'summary.json', seals['summary']).read_bytes())
        bundle[batch] = {'sha': seals['scores'], 'rows': {}}
        for k in keys:
            record = summary[k]
            bundle[batch]['rows'][k] = {view: dict(cut=record[view]['cuts'][0],
                hits=[record[view]['source'][g]['hits'] for g in SOURCES+[REAL]]) for view in VIEWS}
    return bundle


def prior(panel, root, bundle):
    hit = {}
    for batch, cfg in bundle.items():
        with np.load(verified(root/PREVIOUS/batch/'scores.npz', cfg['sha']), allow_pickle=False) as scores:
            for k, expected in cfg['rows'].items():
                cal = panel.align(scores['ids'], scores[k+'_clean'], panel.cal)
                cut = np.sort(cal)[-51]
                pred = []
                for view, idx in zip(VIEWS, ['ids', 'cids'], strict=True):
                    labels = panel.align(scores[idx], scores[k+'_'+view], panel.dev) > cut
                    counts = [int(labels[panel.group == g].sum()) for g in SOURCES+[REAL]]
                    require(abs(cut-expected[view]['cut']) < 1e-10 and counts == expected[view]['hits'], k+view)
                    pred.append(labels)
                hit[k] = np.array(pred)
    common = ~(hit['D_trace_rare'] | hit['F_trace_rare']).any(axis=0)
    require(panel.counts(common) == [2462, 1848], 'joint decisions')
    return common, hit


def overlaps(panel, common, hit):
    def within(mask):
        subset = common & mask
        return dict(n=panel.counts(subset), **{k: panel.counts(subset & hit[k].all(0)) for k in
                    ['D_only', 'A_only', 'F_only', 'D_join', 'A_join', 'D17_rate', 'D17_count']},
                    D_not_A=panel.counts(subset & hit['D_only'].all(0) & ~hit['A_only'].any(0)),
                    D_and_F=panel.counts(subset & hit['D_only'].all(0) & hit['F_only'].all(0)))

    return dict(order=['fake', 'real'], matched_source_counts=2*10*len(hit),
                both_views=within(True), motion={j: within(panel.bins == j) for j in range(10)},
                by_source={g: within(panel.group == g) for g in SOURCES+[REAL]})


if __name__ == '__main__':
    if sys.argv[1] == 'bundle':
        print(json.dumps(prior_bundle()))
    else:
        runs = Path(sys.argv[1])
        cohort = Panel(runs)
        print(json.dumps(overlaps(cohort, *prior(cohort, runs, json.load(sys.stdin))), allow_nan=False))
