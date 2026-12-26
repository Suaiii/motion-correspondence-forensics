"""Compare two independent reconstructions; publish only if every required check passes."""
from collections import Counter
from pathlib import Path
import numpy as np
from swap import CELLS, OUT, SPEC, check, free, pin, read, sha, version
from swap_stats import ARMS, CONTRASTS, GROUPS, KEYS, REAL


def compare(cells, estimates, independent):
    n = Counter()
    err = Counter()

    def equal(category,left,right,where):
        x,y = np.asarray(left),np.asarray(right)
        check(x.shape==y.shape, ('shape',where))
        gap = float(np.max(np.abs(x-y)))
        check(gap<1e-12,(where,gap))
        err[category] = max(err[category],gap)
        n[category] += x.size

    check(independent['verified'] and independent['order']==KEYS and
          independent['draws']==SPEC['resamples'] and independent['rng']==SPEC['rng'],'bootstrap design')
    check(set(cells)==set(independent['cells'])=={f'{s}-{a}' for s,a in CELLS},'all cells')
    for key,cell in cells.items():
        other = independent['cells'][key]
        for k in ('threshold','sd','tail'):
            equal('cut_scale_tail',cell[k],other[k],(key,k))
        for g in GROUPS:
            a,b = cell['groups'][g],other['groups'][g]
            for k in ('n','hits','margin','added_error','corrected','both_correct','both_wrong'):
                equal('means' if k=='margin' else 'integers',a[k],b[k],(key,g,k))
            good = np.array(a['both_correct'])+a['corrected']
            bad = np.array(a['both_wrong'])+a['added_error']
            check(np.all(good+bad==a['n']) and np.array_equal(a['hits'],bad if g in (REAL,'low','other')
                  else good),'joint errors')
    for key in (*ARMS,'SD-OD','SD-SF'):
        for metric in ('fpr','recall','margin','real_margin'):
            for choice in (*KEYS,*CONTRASTS):
                item = estimates[key][metric][choice]
                ref = independent['estimates'][key][metric][choice]
                equal('point',item['point'],ref[0],(key,metric,choice))
                equal('bounds',item['ci'],ref[1:],(key,metric,choice))
    return dict(checked=dict(n),max_error=dict(err))


def main():
    free(OUT)
    code = version()
    stat = read(OUT/'statistics.json')
    independent = read(OUT/'independent.json')
    check(stat['verified'] and all(stat[k]==v for k,v in code.items()) and
          stat['receipt']==sha(OUT/'receipt.json')==independent['receipt_sha256'] and
          independent['code_sha256']==sha(Path(__file__).with_name('swap_independent.py')), 'releases')
    files = {k:sha(OUT/(k+'.json')) for k in ('cells','estimates','independent','statistics','receipt')}
    check(all(files[k]==stat['files'][k] for k in ('cells','estimates')), 'statistics seal')
    result = compare(read(OUT/'cells.json'),read(OUT/'estimates.json'),independent)
    pin(OUT/'verification.json',dict(**code,verified=True,**result,files=files))
    print('independently matched',result,flush=True)


if __name__=='__main__':
    main()
