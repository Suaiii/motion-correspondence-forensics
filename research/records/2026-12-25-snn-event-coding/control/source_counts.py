"""Verify C's aggregate CSV against control and pivot integer counts by source.

Feed eval/<C commit>/full/per_source_metrics.csv on stdin. The original, just
like the model scores, stays on the server. No source-specific recalibration.
"""
import csv
import hashlib
import io
import math
import sys
from collections import defaultdict
from statistics import mean

from tables import ARMS, CONFIG, HELD, SEEDS, csv_out, load, verify

FAKES = [*HELD, CONFIG['seen'], CONFIG['mixed']]
MACRO = '__held_macro__'
REFS = ('SEMANTIC', 'STATISTICS')
PANELS = {'clean': 'clean', 'clean_common_crf32': 'clean_crf32',
          'crf32': 'crf32', 'scale320': 'scale320', 'scale480': 'scale480'}


def pivot(stream):
    seal = load('compare')
    assert seal['verified'] and seal['n_endpoints'] == 108
    data = stream.read()
    assert hashlib.sha256(data).hexdigest() == seal['output_sha256']['per_source_metrics.csv']
    table = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(data.decode())):
        key = (row['seed'], row['arm'], row['score'], row['view'])
        assert row['group'] not in table[key]
        table[key][row['group']] = row
    expected = {(str(s), a, k, v) for s in SEEDS for a in ARMS for k in ('raw', 'fusion') for v in PANELS}
    expected |= {('REF', a, 'raw', v) for a in REFS for v in PANELS}
    assert set(table) == expected

    refs = verify('references_references', load('references_receipt')['files']['references'])
    results = verify('full_means', load('full_receipt')['files']['means'])
    ranking = load('scale_counts')
    assert ranking['verified'] and ranking['seeds']==SEEDS
    rows = []
    for (s, a, k, v), values in sorted(table.items()):
        assert set(values) == {*FAKES, MACRO}
        avg = values[MACRO]
        panel = PANELS[v]
        for field in ('threshold', 'false_positives', 'real_n', 'fpr'):
            assert len({q[field] for q in values.values()}) == 1
        assert avg['threshold'] == table[s, a, k, 'clean'][MACRO]['threshold']
        assert math.isfinite(float(avg['threshold']))
        out = dict(seed=s, arm=a, score=k, view=panel, threshold=avg['threshold'],
                   false_positives=int(avg['false_positives']), real_n=int(avg['real_n']))
        assert out['real_n'] == refs[panel]['semantic']['source'][CONFIG['real']]['n']
        assert abs(out['false_positives']/out['real_n'] - float(avg['fpr'])) < 1e-12
        for g in FAKES:
            hit, n = int(values[g]['hits']), int(values[g]['n'])
            assert 0 <= hit <= n and n == refs[panel]['semantic']['source'][g]['n']
            assert abs(hit/n - float(values[g]['rate'])) < 1e-12
            out[g+'_hits'], out[g+'_n'] = hit, n
        for field in ('equal_fpr_recall','auc'):
            assert abs(mean(float(values[g][field]) for g in HELD)-float(avg[field])) < 1e-12
        assert abs(mean(out[g+'_hits']/out[g+'_n'] for g in HELD) - float(avg['rate'])) < 1e-12
        if s == 'REF':
            src = refs[panel][a.lower()]['source']
            assert out['false_positives'] == src[CONFIG['real']]['hits']
            assert all(out[g+'_hits'] == src[g]['hits'] for g in FAKES)
            for g in FAKES:
                for field, column in (('equal','equal_fpr_recall'),('auc','auc')):
                    assert abs(src[g][field]-float(values[g][column])) < 1e-12
        rows.append(out)
    for view, v in PANELS.items():
        for a in ARMS:
            for k in ('raw', 'fusion'):
                subset = [r for r in rows if (r['view'], r['arm'], r['score']) == (v, a, k)]
                target = results[v][a][k]
                assert len(subset) == len(SEEDS)
                assert math.isclose(mean(r['false_positives']/r['real_n'] for r in subset),
                                    target['fpr'], abs_tol=1e-12, rel_tol=0)
                for g in FAKES:
                    actual = mean(r[g+'_hits']/r[g+'_n'] for r in subset)
                    assert abs(actual - target['source'][g]) < 1e-12
                    for field, column in (('equal','equal_fpr_recall'),('auc','auc')):
                        source = mean(float(table[str(s),a,k,view][g][column]) for s in SEEDS)
                        assert abs(source-ranking['ranking'][a+'/'+k][v][g][field]) < 1e-12
    return rows


if __name__ == '__main__':
    csv_out('source_counts', pivot(sys.stdin.buffer))
