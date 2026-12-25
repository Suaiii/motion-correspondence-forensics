"""Two implementations must agree even under source imbalance and calibration drift."""
from pathlib import Path
import sys
import unittest
import numpy as np
from score import POP, SEEDS, MODELS, VIEWS, compute
from compare import concordance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'event_c'))
from bootstrap import paired_bootstrap
from evaluate import make_fusion
from metrics import threshold


class BootstrapComparison(unittest.TestCase):
    def test_multiplicity_vs_index_resampling(self):
        rng = np.random.default_rng(116)
        ids = [f'c{i}' for i in rng.permutation(1000)]
        rows = {sid:dict(label=0,split='calibration') for sid in ids}
        for j,g in enumerate(POP):
            for i in range(6+3*j):
                rows[f'{g}#{i}']=dict(label=int(j>0),generator=g if j else '',real_source='' if j else g,
                                      split='development_test',ancestor_id=f'{g}@{99-i}',expected_sha256=f'{j}.{i}')
        dev = {i:r for i,r in rows.items() if i not in ids}
        def scores(scale):
            return {v:{i:rng.normal((1.4+.25*int(v=='crf32'))*r['label'],scale)
                       for i,r in (rows if v=='clean' else dev).items()} for v in VIEWS}
        sem=scores(1.1)
        fits, vals, models = {}, {}, {}
        for j,arm in enumerate(MODELS[:6]):
            models[arm]={}
            for s in SEEDS:
                x=scores(.9+.05*j)
                models[arm][s]=x
                _,f=make_fusion(sem['clean'],x['clean'],ids)
                fits[s,arm]=dict(fusion=f)
                y=[x['clean'][i] for i in ids]
                vals[s,arm]=dict(**x,__raw_cutoffs={'5pct':threshold(y,.05)},
                                 __fusion_cutoffs={'5pct':f['threshold_5pct']})
        draws=57
        out=compute(rows,dict(crf32=list(dev),calibration=sorted(ids)),sem,models,draws)
        ref={k:paired_bootstrap(dict(rows=rows),dict(rows=dev),vals,sem,fits,draws=draws,
                                recalibrate=k=='recalibrated',chunk_size=11)
             for k in ('frozen','recalibrated')}
        result=concordance(out,ref,draws)
        self.assertEqual(result['checked'],228)
        self.assertLess(result['max_abs'],1e-13)
        changed=out['raw']['TD-SD']['crf32']['recall']
        self.assertNotEqual(changed['frozen'],changed['recalibrated'])
        self.assertAlmostEqual(np.mean(list(changed['without_source'].values())),changed['point'])
        self.assertAlmostEqual(np.mean(changed['without_seed']),changed['point'])


if __name__=='__main__':
    unittest.main()
