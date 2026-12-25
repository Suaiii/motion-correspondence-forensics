"""Compare independently reconstructed estimates with C's sealed CPU report."""
import numpy as np
from score import HELD, MODELS, SEEDS, VIEWS, N, RNG
from material import ROOT, check, read, sha, pin, free, snapshot

EVALUATOR = '1b6bff6961d7af4d9763350b8921aff06de179f3'


def concordance(out, bootstrap, draws=N):
    errors=[]
    def verify(ref,t,mine):
        check(bootstrap[t]['draws']==draws and bootstrap[t]['seed']==RNG and
              bootstrap[t]['calibration_resampled']==(t=='recalibrated'), 'wrong resamples')
        obs=np.array([ref['point'], *ref['interval95']])
        exp=np.array([mine['point'], *mine[t]])
        errors.extend(np.abs(obs-exp))
    for t,b in bootstrap.items():
        for kind,x in out.items():
            est=b['estimands'][kind]
            for view in VIEWS:
                for key,field in (('TD-SD','TD_minus_SD'),('TC-SC','TC_minus_SC'),('I','I')):
                    mine=x[key][view]['recall']
                    verify(est[view][field],t,mine)
                for arm in MODELS[:6]:
                    mine=x[arm][view]['fpr']
                    verify(b['mean_actual_fpr'][kind][view][arm],t,mine)
            mine=x['I']['crf32_minus_clean']['recall']
            verify(est['P_I_crf_minus_clean_common'],t,mine)
    check(len(errors)==228 and np.max(errors)<1e-11,'bootstrap disagreement '+str(max(errors)))
    return dict(checked=len(errors),max_abs=float(np.max(errors)))


def check_direct(cells, report):
    errors=[]
    def compare(a,b):
        errors.append(abs(float(a)-float(b)))
    for s in SEEDS:
        for arm in MODELS:
            key=f'{s}/{arm}'
            for v in ('clean','crf32','clean_common_crf32','scale320','scale480'):
                panel='clean_crf32' if v=='clean_common_crf32' else v
                for kind in ('raw','fusion'):
                    this=cells[key][panel][kind]
                    other=report['rates'][str(s)][v][arm][kind]
                    for mine,theirs in (('eq','held_macro_equal_fpr_recall'),('fpr','fpr'),
                                        ('recall','held_macro_recall'),('auc','held_macro_auc'),
                                        ('worst_recall','weakest_held_recall')):
                        compare(this[mine],other[theirs])
                    compare(other['held_n_sources'],len(HELD))
                    for group,val in this['source'].items():
                        if group=='kinetics400':
                            compare(val['hits'],other['false_positives'])
                            compare(val['n'],other['real_n'])
                            continue
                        target=other['groups'][group]
                        for mine,theirs in (('hits','hit'),('n','n'),('rate','recall'),
                                            ('equal','equal_fpr_recall'),('auc','auc')):
                            compare(val[mine],target[theirs])
                    if v=='crf32':
                        changes=cells[key][panel]['transitions'][kind]
                        counts=report['paired_transition'][f'{key}/{kind}']
                        for label,tail in [('real','false_positive'),('fake','false_negative')]:
                            selected=[m for g,m in changes.items() if (g=='kinetics400')==(label=='real')]
                            for mine,theirs in (('both','both_correct'),('lost','new_'+tail),
                                                ('corrected','corrected_'+tail),('missed','both_wrong'),('n','n')):
                                compare(sum(m[mine] for m in selected),counts[label][theirs])
    check(len(errors)==17550 and np.max(errors)<1e-11, 'group disagreement '+str((len(errors),max(errors))))
    return dict(checked=len(errors),max_abs=float(np.max(errors)))


def main():
    free(ROOT)
    version=snapshot()
    d=ROOT/'eval'/EVALUATOR/'full'
    c=read(d/'receipt.json')
    check(c['verified'] and c['commit']==EVALUATOR and c['mode']=='full' and not c['gpu_visible']
          and all(sha(d/k)==v for k,v in c['output_sha256'].items()) and
          len(c['endpoints']['endpoint_files'])==108, 'C receipt')
    for key,item in c['endpoints']['endpoint_files'].items():
        s,arm,v=key.split('/')
        path=ROOT/'train'/('seed'+s)/arm
        check(sha(path/(v+'.ready.json'))==item['ready'] and sha(path/(v+'.npz'))==item['npz'],
              'C prediction digest')
    report=read(d/'results.json')
    check(report['verified'] and not report['missing_endpoints'],'C report incomplete')
    full=ROOT/'control/full'
    score=ROOT/'control/score'
    receipt=read(score/'receipt.json')
    check(receipt['paired_receipt']==sha(full/'receipt.json') and receipt['verified'] and
          all(sha(score/(k+'.json'))==v for k,v in receipt['files'].items()) and
          read(full/'receipt.json')['files']['cells']==sha(full/'cells.json'),'reconstruction hashes')
    results=check_direct(read(full/'cells.json'),report)
    bootstrap=concordance({k:read(score/(k+'.json')) for k in ('raw','fusion')},report['bootstrap'])
    summary=dict(verified=True,commit=version['commit'],evaluator=EVALUATOR,direct=results,intervals=bootstrap,
                 c_receipt_sha256=sha(d/'receipt.json'),output_sha256=c['output_sha256'],
                 score_receipt_sha256=sha(score/'receipt.json'),n_endpoints=108)
    pin(ROOT/'control/compare.json',summary)
    print(summary)


if __name__=='__main__':
    main()
