"""Release gate for the portable pulse sender and receiver on frozen development grids."""
import numpy as np
import torch
import match_stream as stream
import match_predict_eval as trial
from match_predict_eval import (main, bal, check, read, DATA, sha, free, pin,
                                checks, lock_new)

DEST = main.OUT/'inference'


def run():
    version = main.version()
    torch.set_num_threads(2)
    root = trial.OUT
    meta = read(root/'receipt.json')
    ref = read(DEST/'trace.json')
    wd = stream.detector.WEIGHTS
    check(sha(root/'receipt.json')=='4b2e3c1edd82d7144ed9e74cbb012aeaf7d7cd7d76f2d15133931fa4ab30c9f8'
          and sha(root/'usage.json')==meta['files']['usage'],'transmission study')
    check(ref['verified'] and sha(wd)==ref['model'] and
          all(sha(stream.detector.counts.HERE/k)==v for k,v in ref['scripts'].items()),'package')
    model = read(wd)
    _,sets,ids,cids = checks.sources()[:4]
    costs = read(root/'usage.json')['E']
    reports = {}
    for view,order in zip(trial.CFG['views'],[ids,cids]):
        panel = checks.align(order,sets[view])
        data = torch.load(DATA/(view+'.pt'),weights_only=True,map_location='cpu',mmap=True)
        check([row['sample_id'] for row in data['rows']]==order,'IDs')
        usage = []
        for x,y in zip(data['residual'].split(64),data['video'].split(64),strict=True):
            raw = x.numpy()
            d = stream.transmit(raw)
            check(d.dtype==np.int8 and np.array_equal(d,trial.pulse.transmit(x.double(),'E').numpy()),
                  'cross-implementation signed messages')
            codes = stream.receive(d)
            check(np.array_equal(codes,stream.detector.counts.spikes(raw)),'receiver')
            scores,batch_costs = stream.predict(d,model,y.numpy())
            original = stream.detector.predict(raw,model,y.numpy())
            check(set(scores)==set(original)==set(model['cuts']) and
                  all(np.array_equal(z,original[k]) for k,z in scores.items()),'detector scores')
            usage.append(batch_costs)
        totals = {}
        for tag,source in [('absolute','full'),('delta','cost')]:
            expected = costs[view][source]['all']
            totals[tag] = {k:int(np.concatenate([q[tag][k] for q in usage])[panel].sum()) for k in expected}
            check(all(totals[tag][k]==obj['total'] for k,obj in expected.items()),'message cost')
        reports[view] = dict(rows=len(order),count_rows=len(panel),totals=totals,
                             pulses_checked=len(order)*8*7*196,scores_checked=3*len(order),
                             max_abs=0,flips=[0,0])
        print(view,reports[view],flush=True)
    check(version==main.version(),'version')
    pin(DEST/'stream.json',dict(**version,verified=True,source=sha(DEST/'trace.json'),
        predict=sha(root/'receipt.json'),scripts={k:sha(stream.detector.counts.HERE/k)
            for k in ['match_stream.py','match_innovation.py']},results=reports))


if __name__=='__main__':
    free(DEST,32<<20)
    with lock_new(DEST/'stream.lock'):
        run()
