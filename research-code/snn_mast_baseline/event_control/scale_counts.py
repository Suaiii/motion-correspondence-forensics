"""Export original resize-panel integers and per-source ranking diagnostics."""
from statistics import mean

from material import ROOT, check, free, pin, read, sha, snapshot
from paired import MODELS, SEEDS, SOURCES, REAL, HELD


def rankings(cells, means):
    """Use the same real videos across sources, never a separate source threshold."""
    diagnostics = {}
    for arm in MODELS:
        for kind in ('raw', 'fusion'):
            by_panel = diagnostics[arm+'/'+kind] = {}
            for panel in means:
                docs = [cells[f'{s}/{arm}'][panel][kind]['source'] for s in SEEDS]
                by_panel[panel] = group = {}
                for g in SOURCES:
                    if g != REAL:
                        group[g] = {field: mean(x[g][field] for x in docs) for field in ('equal', 'auc')}
                for field, summary in (('equal', 'eq'), ('auc', 'auc')):
                    macro = mean(group[g][field] for g in HELD)
                    check(abs(macro-means[panel][arm][kind][summary]) < 1e-12, 'ranking macro')
    return diagnostics


def main():
    free(ROOT)
    review = ROOT/'control/full'
    receipt = read(review/'receipt.json')
    check(receipt['n_models']==27 and receipt['checked'] and all(
        sha(review/(f+'.json')) == receipt['files'][f] for f in ('cells','means','references')),
        'full report integrity')
    cells = read(review/'cells.json')
    means = read(review/'means.json')
    refs = read(review/'references.json')
    counts = {g:refs['clean_scale']['semantic']['source'][g]['n'] for g in SOURCES}
    check(counts[REAL]==512 and sum(counts.values())==1208, 'resize originals')
    output = {}
    for arm in MODELS:
        for kind in ('raw','fusion'):
            group = {}
            for g in SOURCES:
                docs = [cells[f'{s}/{arm}']['clean_scale'][kind]['source'][g] for s in SEEDS]
                check(all(x['n']==counts[g] for x in docs), 'denominator')
                hits = [x['hits'] for x in docs]
                check(abs(sum(hits)/len(hits)/counts[g]-means['clean_scale'][arm][kind]['source'][g])<1e-12,
                      'clean scale rates')
                group[g] = hits
            output[arm+'/'+kind] = group
    pin(ROOT/'control/scale_counts.json',dict(verified=True,commit=snapshot()['commit'],
        parent=sha(review/'receipt.json'),counts=counts,seeds=SEEDS,positive=output,
        ranking=rankings(cells,means),
        rule='One common original panel for scale320 and scale480. Real positives are errors.'))
    print(len(output)*len(SEEDS)*len(SOURCES), 'paired original hit counts')


if __name__ == '__main__':
    main()
