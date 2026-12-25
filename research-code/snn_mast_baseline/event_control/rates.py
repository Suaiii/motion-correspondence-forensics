"""Second implementation: one real denominator, nine equally weighted unseen sources."""
import numpy as np
from material import CONFIG, check

HELD = tuple(CONFIG['unseen'])
REAL, SEEN, MIX = CONFIG['real'], CONFIG['seen'], CONFIG['mixed']
SOURCES = (REAL, SEEN, *HELD, MIX)


def cutoffs(cal):
    a = np.asarray(cal, np.float64)
    check(a.shape == (1000,) and np.isfinite(a).all(), 'calibration identity')
    return np.sort(a)[[-51,-11]]


def auc(x, y):
    # Pairwise split via ranks of the joint score vector, with average ties.
    n = len(x)
    a = np.concatenate((x,y))
    _, idx, counts = np.unique(a, return_inverse=True, return_counts=True)
    avg = np.cumsum(counts) - (counts-1)*.5
    return float((avg[idx[n:]].sum()-len(y)*(len(y)+1)*.5)/(len(y)*n))


def evaluate(scores, labels, cuts):
    x = np.asarray(scores, np.float64)
    check(np.isfinite(x).all() and len(x)==len(labels) and set(labels)==set(SOURCES),'score population')
    grouped = {s:x[labels==s] for s in SOURCES}
    real = grouped[REAL]
    target = .05 * len(real)
    value = np.partition(real, -int(np.ceil(target)))[-int(np.ceil(target))]
    prop = (target - np.count_nonzero(real>value)) / np.count_nonzero(real==value)
    cells = {}
    for source, v in grouped.items():
        hits = int(np.sum(v>cuts[0]))
        hits1 = int(np.sum(v>cuts[1]))
        cell = dict(n=len(v), hits=hits, rate=hits/len(v), hits1=hits1, rate1=hits1/len(v))
        if source != REAL:
            cell.update(auc=auc(real,v), equal=float(((v>value) + prop*(v==value)).mean()))
        cells[source] = cell
    def avg(field, groups=HELD):
        return sum(cells[s][field] for s in groups) / len(groups)
    low = min(HELD, key=lambda s: cells[s]['rate'])
    return dict(cuts=cuts.tolist(), source=cells, recall=avg('rate'), fpr=cells[REAL]['rate'],
                auc=avg('auc'), eq=avg('equal'), seen=cells[SEEN]['rate'], mixed=cells[MIX]['rate'],
                worst=low, worst_recall=cells[low]['rate'], recall1=avg('rate1'), fpr1=cells[REAL]['rate1'],
                ten=avg('rate', (*HELD,MIX)), no_sora=avg('rate', [s for s in HELD if s!='Sora']))
