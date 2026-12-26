"""Export only a 896-column readout and verify its independent inference implementation."""
import numpy as np
import torch
import match_predict as deploy
import match_pair as pair
from match_pair import main, b, free, check, sha, read, pin, lock_new
from rates import cutoffs

DEST = main.OUT/'inference'


def run():
    info = main.version()
    root = main.OUT/'bank4'
    rec = read(root/'receipt.json')
    check(sha(root/'check.json')==pair.CFG['audit'] and sha(root/'receipt.json')==read(root/'check.json')['bank_receipt']
          and sha(root/'models.json')==rec['files']['models'],'vetted source')
    cfg = read(deploy.HERE.parent/'event_b/config.json')
    rows,sets,ids,cids = b.checks.sources()[:4]
    scores = pair.load_scores('bank4',['D_count'],rows,sets)['D_count']
    limits = cutoffs(pair.paired.take(scores['clean'],sets['calibration']))
    model = read(root/'models.json')['D_count']
    specification = dict(method='bank4/D_count',operator='>',cut_5=float(limits[0]),cut_1=float(limits[1]),
        mean=model[0],scale=model[1],weights_bias=model[2],features_sha256=cfg['features_sha256'],
        xclip_sha256=cfg['xclip_sha256'],backbone_revision=cfg['xclip_revision'],
        development_only=True,calibration_n=1000,model_source=rec['files']['models'])
    pin(DEST/'d_count.json',specification)
    results = {}
    for key,order in [('clean',ids),('crf32',cids)]:
        archive = torch.load(b.DATA/(key+'.pt'),mmap=True,weights_only=True,map_location='cpu')
        check(order==[x['sample_id'] for x in archive['rows']],'order')
        truth = pair.paired.take(scores[key],order)
        z = np.concatenate([deploy.predict(t.numpy(),specification) for t in archive['residual'].split(64)])
        flips = [int(((z>c)!=(truth>c)).sum()) for c in limits]
        err = float(np.max(np.abs(z-truth)))
        check(not any(flips) and err<1e-8,'deployable predictions')
        results[key] = dict(n=len(z),flips=flips,max_abs=err)
        print(key,results[key],flush=True)
    check(info==main.version(),'version')
    pin(DEST/'receipt.json',dict(**info,verified=True,source=pair.CFG['audit'],
        model=sha(DEST/'d_count.json'),script=sha(deploy.HERE/'match_predict.py'),results=results))


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    free(DEST,32<<20)
    with lock_new(DEST/'export.lock'):
        run()
