"""Development-only fixed threshold contract. No threshold tuning on test rows."""
import math

def require(ok, message="invalid contract"):
    if not ok: raise ValueError(message)

def calibrate(rows, alpha):
    require(0 < alpha < 1)
    require(rows and all(r['label']==0 and r['condition']=='clean' and r['split']=='calibration' for r in rows))
    scores=sorted(r['score'] for r in rows)
    require(all(math.isfinite(s) for s in scores))
    # score > threshold means fake; empirical calibration FPR <= alpha.
    return scores[max(0, math.ceil((1-alpha)*len(scores))-1)]

def audit(rows, train_sources, calibration_sources, seen_conditions):
    require(not (set(train_sources)&set(calibration_sources)), "train calibration overlap")
    require(rows and all(r['split']=='development_test' for r in rows), 'sealed/final forbidden')
    require(not ({r['ancestor_id'] for r in rows} & (set(train_sources)|set(calibration_sources))), 'source leakage')
    require(len({r['sample_id'] for r in rows})==len(rows))
    for r in rows:
        require(r['label'] in (0,1) and math.isfinite(r['score']))
        require(r['unseen']==(r['condition'] not in seen_conditions), 'unseen mismatch')

def metrics(rows, threshold):
    require(math.isfinite(threshold), "invalid threshold")
    require(all(math.isfinite(r["score"]) for r in rows), "invalid scores")
    result={}
    for c in sorted({r['condition'] for r in rows}):
        group=[r for r in rows if r['condition']==c]
        real=[r for r in group if r['label']==0]; fake=[r for r in group if r['label']==1]
        result[c]={'n_real':len(real),'n_fake':len(fake),'fpr':sum(r['score']>threshold for r in real)/len(real) if real else None,'recall':sum(r['score']>threshold for r in fake)/len(fake) if fake else None}
    return result


def evaluate(rows, calibration, alpha, train_sources, seen_conditions):
    calibration_sources={r["ancestor_id"] for r in calibration}
    threshold=calibrate(calibration, alpha)
    audit(rows, train_sources, calibration_sources, seen_conditions)
    return {"threshold":threshold,"metrics":metrics(rows,threshold)}
