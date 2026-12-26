"""Replay the learned cells from their released states, then compare with K and F/Z."""
import numpy as np
import torch
import match_learn as task
from match_learn import main,bal,CFG,OUT,engine,neurons,read,check,sha,free,lock_new,pin,b,pair
from match_pair import ev,paired,SEEDS


def replay(archive,params,arm):
    gain,leak,rho = params
    if arm in ('Z','F'):
        leak = np.zeros_like(leak)
    levels = []
    residual = 0.
    for i in range(8):
        step = archive[:,i]
        v = 16*step/(step+gain[:,None,None])+leak[:,None,None]*residual
        pulse = (v if arm=='F' else np.floor(v+.5)).clip(0,16)
        residual = v-pulse
        levels.append(pulse/16)
    spikes = np.stack(levels,axis=1)
    import match_predict
    count = match_predict.relations(spikes)
    x = spikes[:,2:].reshape(len(spikes),6,7,196)
    centered = x-x.mean(-1,keepdims=True)
    parts = [count]
    for a in (centered,centered/np.sqrt(x.var(-1,keepdims=True)+.02**2)):
        history = []
        for end in range(1,6):
            weights = rho[None]**np.arange(end-1,-1,-1)[:,None]
            history.append(np.einsum('btck,tc->bck',a[:,:end],weights/weights.sum(0)))
        prev = np.stack(history,axis=1)
        diff = a[:,1:]-prev
        for other in (diff,prev):
            p = (diff@other.swapaxes(-2,-1)/196).reshape(len(a),5,49)
            parts += [p.mean(1),p.std(1)]
    return np.column_stack(parts)


def load(info,rows,sets):
    init = read(bal.OUT/'models.json')
    start = read(OUT/'training.json')
    check(start['verified'] and all(start[k]==info[k] for k in ['kernel','settings','protocol','bank']), 'seals')
    books = {kind:{arm:{} for arm in CFG['arms']} for kind in ('refit','joint')}
    audit = {}
    packs = {v:torch.load(b.DATA/(v+'.pt'),map_location='cpu',weights_only=True,mmap=True)
             for v in CFG['views']}
    for s in SEEDS:
        orig = read(main.TRAIN/f'seed{s}/SD/identity.json')['epoch_order']
        for arm in CFG['arms']:
            folder = OUT/f'seed{s}'/arm
            rec = read(folder/'release.json')
            check(start['training'][str(s)][arm]==sha(folder/'release.json') and
                  rec['epoch_order']==orig and rec['steps']==1880 and rec['visits']==120000 and
                  all(sha(folder/k)==v for k,v in rec['files'].items()),'release')
            net = neurons.Neurons(arm,init[('D' if arm=='K' else arm)+'_trace_rare'])
            check(engine.model_hash(net)==rec['initial'],'initial')
            net.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True))
            check(engine.model_hash(net)==rec['state'] and np.array_equal(net.factors().detach().numpy(),rec['factors']),
                  'terminal state')
            models = dict(joint=[p.detach().numpy() for p in (net.mean,net.scale,net.beta)],
                          refit=[np.array(x) for x in read(folder/'linear.json')])
            for k in books:
                books[k][arm][s] = {}
            record = audit[f'{s}_{arm}'] = dict(factors=rec['factors'],activity=rec['activity'],seconds=rec['seconds'],
                initial=rec['initial'],state=rec['state'],release=sha(folder/'release.json'),
                training=[rec['training'][0],rec['training'][-1]],refit=rec['refit'],replay={})
            with np.load(folder/'scores.npz',allow_pickle=False) as data:
                for v,field in zip(CFG['views'],['ids','cids']):
                    order = [r['sample_id'] for r in packs[v]['rows']]
                    check(data[field].tolist()==order and len(set(order))==len(order) and
                          set(order)==set(rows if v=='clean' else sets[v]),'score ID')
                    x = np.vstack([replay(t.double().numpy(),np.asarray(rec['factors']),arm)
                                   for t in packs[v]['residual'].split(96)])
                    record['replay'][v] = {}
                    for k in books:
                        z = data[k+'_'+v]
                        values = b.score(x,models[k])
                        err = float(np.max(abs(z-values)))
                        book = books[k][arm][s]
                        book[v] = dict(zip(order,z,strict=True))
                        thresholds = b.cutoffs(paired.take(book['clean'],sets['calibration']))
                        dev = np.asarray([rows[i]['split']=='development_test' for i in order])
                        flips = [int(((z[dev]>t)!=(values[dev]>t)).sum()) for t in thresholds]
                        check(err<1e-7 and not any(flips),('replay',arm,s,k,v,err,flips))
                        record['replay'][v][k] = dict(n=len(z),max_abs=err,dev_flips=flips)
            print('replayed',s,arm,flush=True)
        check(audit[f'{s}_D']['initial']==audit[f'{s}_K']['initial'],'paired init')
    return books,audit


def run():
    engine.configure()
    torch.set_num_threads(2)
    info = task.identity()
    rows,sets,seals,meta = ev.load_stage()
    families,audit = load(info,rows,sets)
    design = ev.resampling(rows,sets,CFG['rng'])
    tables,results,intervals,tests = {},{},{},{}
    for mode,books in families.items():
        tables[mode],results[mode] = {},{}
        for arm,q in books.items():
            measures = []
            for seed,book in q.items():
                result = pair.describe(book,sets,meta)
                results[mode][f'{seed}_{arm}'] = result
                measures.append(result)
            avg = tables[mode][arm] = ev.means(measures)
            print(mode,arm,[[round(avg[v][m],4) for m in ['recall','eq','auc','fpr','low']]
                             for v in CFG['views']],flush=True)
        comp = {'D-'+k:{'D':1,k:-1} for k in 'KFZ'}
        ci = intervals[mode] = ev.intervals(books,design,comp)
        for arm in books:
            for v in CFG['views']:
                check(all(abs(tables[mode][arm][v][m]-ci[arm][v][m]['point'])<1e-12
                          for m in ['recall','fpr']),'paired point')
        top,ref = tables[mode]['D'],tables[mode]['K']
        delta = ci['D-K']['crf32']['recall']
        tests[mode] = dict(clean=top['clean']['recall']>=ref['clean']['recall']-.01,crf=delta['point']>=.02,
             eq=top['crf32']['eq']>ref['crf32']['eq'],low=top['clean']['low']<=ref['clean']['low'],
             fpr=all(top[v]['fpr']<=min(.055,ref[v]['fpr']+.005+1e-12) for v in CFG['views']),
             positive=sum(x>0 for x in delta['source'].values())>=5,
             seeds=sum(x>0 for x in delta['seed'])>=2,leave=min(delta['without_source'].values())>0)
    files = {}
    for k,obj in dict(audit=audit,averages=tables,results=results,estimates=intervals).items():
        path = OUT/(k+'.json')
        pin(path,obj)
        files[k] = sha(path)
    check(task.identity()==info,'version')
    pin(OUT/'receipt.json',dict(**info,verified=True,task=CFG['run'],files=files,tests=tests,seals=seals,
        training=sha(OUT/'training.json'),replayed=12*2*(23557+10544),resamples=CFG['resamples'],rng=CFG['rng']))
    print('verified',tests,sha(OUT/'receipt.json'))


if __name__=='__main__':
    free(OUT,128<<20)
    with lock_new(OUT/'eval.lock'):
        run()
