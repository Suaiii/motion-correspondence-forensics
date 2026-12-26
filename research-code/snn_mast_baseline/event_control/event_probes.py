"""CPU probes of the three event groups. A set bit means include a feature group."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')

from collections import Counter
import time
import numpy as np
import torch

from material import (CLEAN, COHORT, CONFIG, DATA, DEV, ROOT, check, free, load_material,
                      name, pin, read, sha, snapshot)
from common import CFG, DOC, REPO, atomic, lock_new
from paired import HEADS, REF, REF_HASH, reference_scores, subsets
from rates import REAL, SEEN, HELD, MIX, SOURCES, cutoffs, evaluate
from refit import fit, score as predict, verify_fit
from contract import original, verify_rows
from motion import panel as motion_panel, brief
from score import boundaries, multiplicities, weighted_hits

RECORD = REPO/'research/records/2026-12-26-snn-event-split'
SPEC = read(RECORD/'run.json')
OUT = ROOT.parent/SPEC['run']/'b'
B = SPEC['b']
MASKS = B['masks']
GROUPS = ('structure', 'difference', 'trajectory')
CONTRASTS = ('111-011', '111-101', '111-110', '100-010')
PARENTS = {
    'control/full/receipt.json': '8e45297c79f4d511379c99097365a1f58575c14e8ae55b2b83170d397bdab0b2',
    'control/motionfull/receipt.json': 'c20bcaab194ed74fd66cd9f544260d587e4a476a0fc107735994925dc92649fd',
    'control/exposure.json': '69a9381028fa6f75cc5ea4509c949398b06359534b1e015ec85ff388e5d4e56d',
}


def version():
    v = snapshot()
    check(ROOT.name == SPEC['upstream'] and sha(DOC.parent/'PLAN.md') == v['plan_sha256']
          and sha(DOC.parent/'run.json') == v['contract_sha256'], 'training contract')
    check(CFG['min_free_gib'] == SPEC['min_free_gib'] == 15
          and SPEC['groups'] == dict(structure=[0,1,2], difference=[3,4], trajectory=[5,6])
          and B == dict(masks=['100','010','001','110','101','011','111'],
                        rng=2026122603, resamples=4000), 'probe contract')
    for path, digest in PARENTS.items():
        check(sha(ROOT/path) == digest, 'changed parent: '+path)
    return dict(commit=v['commit'], archive=v['archive_sha256'], config=sha(RECORD/'run.json'),
                plan=sha(RECORD/'PLAN.md'), protocol=sha(RECORD/'b/PROTOCOL.md'),
                run=SPEC['run'], upstream=SPEC['upstream'], parents=PARENTS)


def columns(mask):
    check(mask in MASKS, 'unknown probe')
    channels = [c for bit, group in zip(mask, GROUPS) if bit == '1' for c in SPEC['groups'][group]]
    # Each time slice contains seven means followed by seven population SDs.
    return [offset+c for offset in range(0, 112, 7) for c in channels]


def stats(residual):
    check(residual.dtype == torch.float32 and tuple(residual.shape[1:]) == (8,7,14,14),
          'feature identity')
    chunks = []
    for part in residual.split(256):
        x = part.flatten(3).double()
        check(torch.isfinite(x).all().item() and not torch.count_nonzero(x[:,0]).item(),
              'invalid event tensor')
        chunks.append(torch.cat([x.mean(-1), x.std(-1, unbiased=False)], -1).flatten(1).numpy())
    return np.concatenate(chunks)


def sources():
    rows, clean = load_material()
    sets = subsets(rows)
    full = read(ROOT/'control/full/receipt.json')
    check(full['checked'] and full['views']['clean'] == CLEAN and
          sha(ROOT/'control/full/references.json') == full['files']['references'], 'reference digest')
    exposure = read(ROOT/'control/exposure.json')
    check(exposure['verified'] and exposure['cohort'] == COHORT and
          not any(exposure['between_splits'].values()), 'real video ID collision')
    n3 = original(ROOT.parents[1]/CONFIG['source'])
    clean_index = verify_rows(clean['rows'], 'clean', n3)
    ids = list(clean_index)
    check(list(rows) == ids and all(rows[i]['index'] == j for j,i in enumerate(ids)), 'clean order')
    seal = read(DATA/'crf32.ready.json')
    check(seal['verified'] and seal['clean_sha256'] == CLEAN and
          sha(DATA/'crf32.pt') == seal['sha256'] == full['views']['crf32'], 'transcode digest')
    crf = torch.load(DATA/'crf32.pt', weights_only=True, map_location='cpu', mmap=True)
    crf_index = verify_rows(crf['rows'], 'crf32', n3, clean_index)
    cids = list(crf_index)
    check(len(cids) == seal['n'] and sorted(cids) == sets['crf32'] and all(
        crf_index[i]['native_pts'] == rows[i]['native_pts'] == crf_index[i]['render']['rendered_pts']
        for i in cids), 'unmatched transcode')
    counts = Counter(name(rows[i]) for i in cids)
    check(counts[REAL] == 2000 and counts[SEEN] == 1000 and counts[MIX] == 668
          and sum(counts[g] for g in HELD) == 6876, 'paired composition')
    train = np.array([rows[i]['split']=='train' for i in ids])
    target = np.array([rows[i]['label'] for i in ids], dtype=np.float64)[train]
    check(len(target) == 12000 and target.sum() == 6000, 'training split')
    edges = np.quantile([r['mean_motion'] for r in rows.values()
                         if r['split']=='train' and name(r)==REAL], np.arange(1,10)/10)
    check(edges.tolist() == read(ROOT/'control/motionfull/receipt.json')['edges']
          and edges[0] == SPEC['motion_lte'], 'motion bins')
    # Keep the original clean predictions. Reconstruct the CRF scores independently
    # with NumPy from the published weights; bound the float64 temporaries by chunking.
    ref = read(REF.with_suffix('.json'))
    check(ref['verified'] and ref['clean_sha256'] == CLEAN and
          ref['sha256'] == sha(REF) == REF_HASH == full['reference_sha256'], 'clean anchors')
    with np.load(REF, allow_pickle=False) as z:
        check(z['sample_id'].tolist() == ids, 'reference order')
        frozen = {k:z[k+'_logit'] for k in HEADS}
    new = [reference_scores({k:crf[k][j:j+256] for k in ('residual','video')}, ref['model'])
           for j in range(0, len(cids), 256)]
    transformed = {k:np.concatenate([chunk[k] for chunk in new]) for k in HEADS}
    check(all(len(x)==len(pack['rows']) for pack in (clean,crf)
              for x in (pack['residual'],pack['video'])), 'tensor row counts')
    return (rows, sets, ids, cids, train, target, edges, frozen, transformed,
            stats(clean['residual']), stats(crf['residual']))


def align(ids, select):
    index = {sid:j for j,sid in enumerate(ids)}
    check(len(index)==len(ids) and len(select)==len(set(select)), 'duplicate identity')
    return np.array([index[i] for i in select], dtype=np.int64)


def view(scores, labels, cuts, bins, semantic):
    metrics = evaluate(scores, labels, cuts)
    predicted = scores > cuts[0]
    by_motion = brief(motion_panel(scores, labels, bins, cuts[0]))
    real = labels==REAL
    for tag, mask in [('low',real & (bins==0)), ('other',real & (bins!=0))]:
        metrics[tag+'_n'] = int(mask.sum())
        metrics[tag+'_fp'] = int(predicted[mask].sum())
    metrics['within'] = by_motion['within']
    metrics['seen_within'] = by_motion['seen_within']
    for g, cell in metrics['source'].items():
        take = labels==g
        if g in HELD:
            cell['within'] = by_motion['source'][g]
        cell['probe_only'] = int((take & predicted & ~semantic).sum())
        cell['semantic_only'] = int((take & ~predicted & semantic).sum())
    return metrics


def transitions(clean, crf, labels, cut):
    truth = labels != REAL
    old, new = (clean > cut)==truth, (crf > cut)==truth
    result = {}
    for g in SOURCES:
        take = labels==g
        result[g] = dict(n=int(take.sum()), both_correct=int((take & old & new).sum()),
                         both_wrong=int((take & ~old & ~new).sum()),
                         added_error=int((take & old & ~new).sum()),
                         corrected=int((take & ~old & new).sum()))
    return result


def intervals(scores, rows, ids, cids, settings=B):
    """Source-stratified ancestor bootstrap, reusing every draw across views and fits."""
    rng = np.random.default_rng(settings['rng'])
    draws = settings['resamples']
    ordered = lambda keys: sorted(keys, key=lambda i: rows[i]['ancestor_id'])
    groups = (REAL,*HELD)
    weights, index = {}, {}
    for g in groups:
        selected = ordered(i for i in cids if name(rows[i]) == g)
        index[g] = (align(ids,selected), align(cids,selected))
        weights[g] = multiplicities(rng,draws,len(selected))
    cal = align(ids, ordered(i for i in ids if rows[i]['split']=='calibration'))
    check(len(cal)==1000, 'calibration denominator')
    cw = np.vstack([np.ones((1,len(cal)), dtype=np.uint8), multiplicities(rng,draws,len(cal))])
    cells = {}
    for mask in MASKS:
        raw = scores['clean_'+mask]
        # The shared routines accept an optional semantic fusion covariate. Keep it zero.
        ratio, cuts = boundaries(np.zeros(len(cal)),raw[cal],cw,False)
        cell = np.empty((2,draws+1,2,len(groups)))
        for j,g in enumerate(groups):
            blank = np.zeros(len(index[g][0]))
            for v, values in enumerate((raw,scores['crf_'+mask])):
                cell[v,:,:,j] = weighted_hits(blank,values[index[g][v]],weights[g],ratio,cuts)
        cells[mask] = cell
    for pair in CONTRASTS:
        left, right = pair.split('-')
        cells[pair] = cells[left] - cells[right]
    output = {}
    for tag, cell in cells.items():
        out = {}
        for panel, array in zip(('clean','crf32','crf32_minus_clean'), (cell[0],cell[1],cell[1]-cell[0])):
            report = {}
            for key, block in (('recall',array[:,:,1:]),('fpr',array[:,:,:1])):
                point = block[0,0]
                limits = np.percentile(block[1:].mean(-1), [2.5,97.5],axis=0)
                item = dict(point=float(point.mean()), frozen=limits[:,0].tolist(),
                            recalibrated=limits[:,1].tolist())
                if key=='recall':
                    item['source'] = dict(zip(HELD,point.tolist()))
                    item['without_source'] = dict(zip(HELD,((point.sum()-point)/(len(point)-1)).tolist()))
                report[key] = item
            out[panel] = report
        output[tag] = out
    return output


def verify_reference(actual, expected):
    for key in ('recall','fpr','auc','eq','seen','mixed','no_sora','ten','recall1','fpr1'):
        check(abs(actual[key]-expected[key])<1e-12, 'anchor metric '+key)
    check(np.max(np.abs(np.subtract(actual['cuts'], expected['cuts']))) < 1e-8, 'anchor threshold')
    for g in SOURCES:
        for key, value in expected['source'][g].items():
            check(abs(actual['source'][g][key]-value)<1e-12, ('anchor source',g,key))


def fit_all(rows, sets, ids, cids, train, target, edges, frozen, transformed, x, y):
    anchors = read(ROOT/'control/full/references.json')
    cal = align(ids,sets['calibration'])
    sem_cuts = cutoffs(frozen['semantic'][cal])
    stats_cuts = cutoffs(frozen['statistics'][cal])
    panels = {}
    for v in ('clean','clean_crf32','crf32'):
        crf = v=='crf32'
        refs = transformed if crf else frozen
        idx = align(cids if crf else ids, sets[v])
        labels = np.array([name(rows[i]) for i in sets[v]])
        bins = np.searchsorted(edges,np.array([rows[i]['mean_motion'] for i in sets[v]]))
        semantic = refs['semantic'][idx]
        verify_reference(evaluate(semantic,labels,sem_cuts),anchors[v]['semantic'])
        panels[v] = (idx,labels,bins,semantic>sem_cuts[0])
    check(sets['clean_crf32']==sets['crf32'], 'pair order')
    scores = dict(sample_id=np.asarray(ids), crf_id=np.asarray(cids),
                  ancestor_id=np.asarray([rows[i]['ancestor_id'] for i in ids]),
                  crf_ancestor_id=np.asarray([rows[i]['ancestor_id'] for i in cids]))
    models, summary, replay = {}, {}, {}
    for mask in MASKS:
        free(OUT)
        cols = columns(mask)
        a = np.ascontiguousarray(x[:,cols])
        b = np.ascontiguousarray(y[:,cols])
        model, fit_info = fit(a[train],target)
        fit_info['independent_gradient'] = verify_fit(a[train],target,model)
        models[mask] = dict(columns=cols,mean=model[0].tolist(),scale=model[1].tolist(),
                            weights_bias=model[2].tolist())
        raw = scores['clean_'+mask] = predict(a,model)
        new = scores['crf_'+mask] = predict(b,model)
        cuts = cutoffs(raw[cal])
        record = dict(threshold=float(cuts[0]), fit=fit_info)
        for v,(idx,labels,bins,semantic) in panels.items():
            z = (new if v=='crf32' else raw)[idx]
            record[v] = view(z,labels,cuts,bins,semantic)
            if mask=='111':
                verify_reference(record[v],anchors[v]['statistics'])
        record['transitions'] = transitions(raw[panels['clean_crf32'][0]],new[panels['crf32'][0]],
                                            panels['crf32'][1], cuts[0])
        for g, cell in record['transitions'].items():
            a0 = record['clean_crf32']['source'][g]
            a1 = record['crf32']['source'][g]
            check(cell['n']==a0['n']==a1['n'] and
                  sum(v for k,v in cell.items() if k!='n')==cell['n'] and
                  (a1['hits']-a0['hits'])*(1 if g!=REAL else -1)==cell['corrected']-cell['added_error'],
                  ('transition mismatch',mask,g))
        if mask=='111':
            for v, current, expected in (('clean',raw,frozen['statistics']),
                                         ('crf32',new,transformed['statistics'])):
                delta = float(np.max(np.abs(current-expected)))
                flips = int(np.sum((current>cuts[0])!=(expected>stats_cuts[0])))
                check(delta < 1e-8 and flips==0, ('reference replay',v,delta,flips))
                replay[v] = dict(n=len(current),max_abs=delta,flips=flips)
            replay['threshold_abs'] = float(abs(cuts[0]-stats_cuts[0]))
        summary[mask] = record
        print('probe fitted',mask,len(cols),fit_info,flush=True)
    return scores, models, summary, replay


def main():
    torch.set_num_threads(2)
    check(not torch.cuda.is_initialized() and os.environ['CUDA_VISIBLE_DEVICES']=='', 'CPU only')
    t0 = time.monotonic()
    v = version()
    free(ROOT,128<<20)
    OUT.mkdir(exist_ok=True,parents=True)
    with lock_new(OUT/'probe.lock'):
        check(not (OUT/'receipt.json').exists(), 'probes already completed')
        pin(OUT/'version.json',v)
        data = sources()
        rows, _, ids, cids = data[:4]
        print('probe material verified',len(ids),len(cids),flush=True)
        scores, models, summary, replay = fit_all(*data)
        del data
        print('verified 111',replay,flush=True)
        estimates = intervals(scores,rows,ids,cids)
        for mask in MASKS:
            for view_name in ('clean','crf32'):
                for metric in ('recall','fpr'):
                    check(abs(estimates[mask][view_name][metric]['point']-
                              summary[mask][view_name][metric])<1e-12, 'paired point disagreement')
        free(OUT,64<<20)
        filename = OUT/'scores.npz'
        if not filename.exists():
            atomic(filename,lambda f:np.savez(f,**scores))
        with np.load(filename,allow_pickle=False) as z:
            check(set(z.files)==set(scores) and all(np.array_equal(z[k],a) for k,a in scores.items()),
                  'probe score readback')
        files = {filename.name:sha(filename)}
        for key, payload in [('models',models),('summary',summary),('intervals',estimates)]:
            p = OUT/(key+'.json')
            pin(p,payload)
            files[p.name] = sha(p)
        check(v==version() and not torch.cuda.is_initialized(), 'execution mutated')
        parent = read(ROOT/'control/full/receipt.json')
        pin(OUT/'receipt.json',dict(**v,verified=True, files=files, replay=replay,
            clean=CLEAN, crf32=parent['views']['crf32'],cohort=COHORT, refs=REF_HASH,
            manifest=CONFIG['source_sha256'], n_clean=len(ids), n_crf=len(cids),
            n_unique_ancestors=len({r['ancestor_id'] for r in rows.values()}),
            n_unique_media=len({r['expected_sha256'] for r in rows.values()}),
            settings=B, numpy=np.__version__, torch=str(torch.__version__),
            elapsed_s=time.monotonic()-t0, free_bytes=free(OUT)))
        print('B complete',sha(OUT/'receipt.json'),flush=True)


if __name__ == '__main__':
    main()
