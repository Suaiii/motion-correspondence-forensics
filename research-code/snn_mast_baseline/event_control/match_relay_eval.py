"""Independent endpoint replay, error transitions and paired intervals for the spiking relay."""
import numpy as np
import torch
import match_relay_fit as task
from match_relay_fit import ev, paired, main, pair, b, name, SEEDS, REAL, HELD, SOURCES, free, check, sha, pin, read, lock_new
from match_relay_fit import relay, CFG, C, DEST, engine, Cache


@torch.inference_mode()
def verify(seed,arm,meta,net,data):
    p = DEST/f'seed{seed}'/(arm+'.pt')
    check(meta['sha256']==sha(p) and meta['steps']==C['steps'] and meta['visits']==120000 and
          meta['initial']==engine.model_hash(net),'paired terminal model')
    net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
    check(engine.model_hash(net)==meta['state'],'weights')
    z = []
    for batch in data.split(256):
        currents = torch.nn.functional.linear(batch,net.synapse.weight,net.synapse.bias)
        state = torch.zeros_like(currents[:,0])
        spikes = []
        for t in range(6):
            v = currents[:,t] if arm=='DZ' else currents[:,t]+net.rho.sigmoid()*state
            count = v.clamp(0,4) if arm.endswith('F') else (v+.5).floor().clamp(0,4)
            spikes.append(count*.25)
            state = v-count
        a = torch.stack(spikes,1)
        readout = torch.cat([a.mean(1),(a.var(1,unbiased=False)+1e-4).sqrt(),a[:,5]],dim=1)
        z.append(net.head(readout).flatten())
    return torch.cat(z).numpy()


def run():
    engine.configure()
    torch.set_num_threads(1)
    info = task.identity()
    stamp = read(DEST/'training.json')
    check(stamp['verified'] and all(stamp[k]==info[k] for k in ('protocol','settings','kernel')),'training seals')
    rows,sets,seals,meta = ev.load_stage()
    books = {arm:{s:{} for s in SEEDS} for arm in CFG['arms']}
    for v,id_key in zip(CFG['views'],('ids','cids')):
        f = DEST/(v+'.npz')
        check(sha(f)==stamp['inputs'][v],'feature archive')
        with np.load(f,allow_pickle=False) as z:
            order = z['sample_id'].tolist()
            check(len(set(order))==len(order) and set(order)==set(rows if v=='clean' else sets[v]),'ID population')
            x = {k:torch.from_numpy(z[k]) for k in 'DF'}
            seq = relay.order(order,CFG['permutation'])
            check(np.array_equal(z['permutation'],seq.numpy()),'permutation')
            x['S'] = x['D'][torch.arange(len(order))[:,None],seq]
        for s in SEEDS:
            p = DEST/f'seed{s}'/'scores.npz'
            rec = stamp['training'][str(s)]
            check(sha(p)==rec['predictions'],'prediction seal')
            with np.load(p,allow_pickle=False) as z:
                check(z[id_key].tolist()==order,'ID alignment')
                for arm in CFG['arms']:
                    torch.manual_seed(s)
                    net = relay.Relay('D' if arm=='SS' else arm[1],CFG)
                    item = rec['models'][arm]
                    check(item['epoch_order']==read(main.TRAIN/f'seed{s}/SD/identity.json')['epoch_order'],'visits')
                    pred = verify(s,arm,item,net,x[arm[0]])
                    check(np.array_equal(z[arm+'_'+v],pred),('replay',s,arm,v))
                    books[arm][s][v] = dict(zip(order,pred,strict=True))
        del x
        print('exact',v,len(order),flush=True)
    books['SD'] = {s:ev.endpoint(s,'SD',sets,seals)[0] for s in SEEDS}
    books.update({k:pair.combine(t) for k,t in pair.load_scores('bank4',['D_count','F_count'],rows,sets).items()})
    top = CFG['main']
    labels = meta['crf32'][0]
    models,averages,errors = {},{},{}
    for key,trial in books.items():
        results = []
        for s,record in trial.items():
            tag = f'{s}_{key}'
            models[tag] = pair.describe(record,sets,meta)
            results.append(models[tag])
            errors[tag] = ev.paired_errors(ev.decisions(books[top][s],sets,labels),ev.decisions(record,sets,labels),labels)
            if key.endswith('_count'):
                break
        averages[key] = ev.means(results)
        print(key,[[round(averages[key][v][k],4) for k in ('recall','eq','auc','fpr','low')] for v in CFG['views']],flush=True)
    contrasts = {top+'-'+k:{top:1,k:-1} for k in books if k!=top}
    contrasts.update({'DF-FF':{'DF':1,'FF':-1},'FD-FF':{'FD':1,'FF':-1},
                      'DD_interaction':{'DD':1,'FD':-1,'DF':-1,'FF':1}})
    results = pair.trim(ev.intervals(books,ev.resampling(rows,sets,CFG['rng']),contrasts),[*CFG['arms'],'SD'])
    for key in books:
        for v in CFG['views']:
            check(all(abs(results[key][v][k]['point']-averages[key][v][k])<1e-12 for k in ('recall','fpr')),'point')
    tests = ev.screen(averages,results,top)
    t,ref = averages[top],averages['D_count']
    keep = dict(recall=all(t[k]['recall']>=ref[k]['recall']-.01 for k in CFG['views']),
            equal=t['crf32']['eq']>=ref['crf32']['eq']-.01,fpr=max(d['fpr'] for d in t.values())<=.055,
            low=t['clean']['low']<=.15)
    files = {}
    for k,obj in dict(averages=averages,estimates=results,results=models,errors=errors).items():
        path = DEST/(k+'.json')
        pin(path,obj)
        files[k] = sha(path)
    check(info==task.identity(),'version')
    pin(DEST/'receipt.json',dict(**info,verified=True,task=CFG['run'],training=sha(DEST/'training.json'),
        files=files,tests=tests,retention=keep,exact_replay=18*(23557+10544),rng=CFG['rng'],resamples=CFG['resamples']))
    print('verified',tests,keep,sha(DEST/'receipt.json'))


if __name__=='__main__':
    free(DEST,32<<20)
    with lock_new(DEST/'evaluate.lock'):
        run()
