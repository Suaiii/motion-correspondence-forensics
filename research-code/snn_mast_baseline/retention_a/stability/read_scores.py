"""CPU ledger for frozen scores only. Never open a checkpoint, video or feature."""
from hashlib import sha256
from itertools import product
import numpy as np

from evidence import (ARMS, CELLS, DIRS, Ledger, N, PAIRS, ROLES, S, SEEDS,
                      SHARED, VIEWS, require, tag)


def same_ids(ids, wanted):
    arr = np.asarray(ids)
    require(arr.ndim==1 and arr.dtype.kind in 'iu' and len(set(arr.tolist()))==len(arr)
            and np.array_equal(arr,wanted), 'wrong or duplicated row IDs')


def make_grid(entries, ids):
    by_id = {r['row']:r for r in entries}
    require(len(entries)==len(by_id)==4576, 'B4 view keys')
    cal,dev = [np.array(sorted(i for i,row in by_id.items() if row['split']==split))
               for split in ('calibration','development_test')]
    require(len(cal)==400 and len(dev)==2979 and all(by_id[i]['role']=='real' for i in cal), 'splits')
    require(all(by_id[i]['role'] in ROLES and by_id[i]['label']==int(by_id[i]['role']!='real')
                for i in np.r_[cal,ids]), 'labels')
    require(ids.shape==(3*N,) and ids.dtype==np.int64 and (np.diff(ids)>0).all() and set(ids)<set(dev), 'panel rows')
    groups = {(by_id[i]['ancestor_id'],by_id[i]['role']):i for i in ids}
    ancestors = sorted({a for a,r in groups})
    require(len(ancestors)==N and len(groups)==len(ids) and
            len(set(by_id[i]['sample_id'] for i in ids))==len(ids) and
            len({by_id[i]['ancestor_id'] for i in cal})==400 and
            not set(ancestors).intersection(by_id[i]['ancestor_id'] for i in cal), 'panel identity')
    grid = np.array([[groups[a,r] for a in ancestors] for r in ROLES])
    ix = np.searchsorted(dev,grid)
    require(np.array_equal(dev[ix],grid), 'join')
    return cal,dev,ix,ancestors


def checked(x,shape):
    require(x.shape==shape and x.dtype==np.float32 and np.isfinite(x).all(), 'FP32 scores')
    return x


def decisions(logits,cut):
    """The penultimate axis follows real, H, W, regardless of training source."""
    require(logits.shape[-2]==3 and np.isfinite(cut), 'role axis or threshold')
    return (logits>cut) != np.array([False,True,True])[:,None]


def verify_arrays(errors, upc, ev):
    require(errors.shape==(S,2,2,2,3,N) and upc.shape==(len(SHARED),2,2,3,3,N)
            and errors.dtype==upc.dtype==bool and np.array_equal(errors[:len(SHARED),:,:,1],upc[:,:,:,0]), 'U identity')
    for i,j,k,m in product(range(S),range(2),range(2),range(3)):
        key = SEEDS[i],DIRS[j],ARMS[k],('real','H','W')[m]
        for v,name in enumerate(VIEWS):
            value = ev.errors.get(key+(name,))
            require(value is None or value==errors[i,j,k,v,m].sum(), ('archived margin',key,name))
        if i >= len(SHARED):
            continue
        for cond,x in zip('UPC',upc[i,j,k,:,m]):
            require(x.sum()==ev.replay[key+(cond,)], ('A decision',key,cond))
        for u,v in PAIRS:
            x,y = [upc[i,j,k,'UPC'.index(t),m] for t in (u,v)]
            require(((~x & y).sum(),(x & ~y).sum())==ev.exchange[key+(u,v)], ('A exchange',key,u,v))
    for j,k,m in product(range(2),range(2),range(3)):
        x,y = errors[:,j,k,:,m].transpose(1,0,2)
        four = ((~x & y).sum(),(x & ~y).sum(),(x & y).sum(),(~x & ~y).sum())
        require(four==ev.swaps[DIRS[j],ARMS[k],('real','H','W')[m]], 'A-R2 transition')


class Scores(Ledger):
    def __init__(self, base, ev):
        super().__init__(base)
        self.ev = ev
        self.run = {k:self.base/v for k,v in ev.roots.items()}
        self.chunk_count = 0
        self.endpoints = []

    def admit(self):
        e = self.ev
        spec = e.ctl['read_only']
        panel = spec['source_index'][str(N)]
        path = self.base/spec['panel_path']/panel['file']
        self.seal(path,panel['sha256'])
        ids = np.load(path,allow_pickle=False)
        require(sha256(ids.astype('<i8').tobytes()).hexdigest()==panel['le_i64'], 'panel bytes')
        entries = self.read(self.run['b4']/'views.json',e.b4['cloud_sha256']['views.json'])['rows']
        self.cal,self.dev,self.ix,self.ancestors = make_grid(entries,ids)
        a = self.read(self.run['ar2']/'inputs.json',e.r2['input_manifest_sha256'])
        same_ids(a['cal'],self.cal)
        same_ids(a['dev'],self.dev)
        require(a['layout'][str(N)]==self.ix.tolist() and a['views']==e.r2['views'] and
                a['commit']==e.r2['execution_commit'] and a['ordered_weights_sha256']==e.r2['ordered_weight_sha256']
                and a['endpoint_count']==len(CELLS), 'A-R2 layout')
        gate = self.read(self.run['ar7']/'admission12.json',e.r7['admissions']['admission12'])
        ret = self.read(self.run['retention']/'admitted12.json',e.ret['stats']['admitted_sha256'])
        require(gate['receipts']=={k:v['seal'] for k,v in e.r7['models'].items()} and
                gate['commit']==self.run['ar7'].name and ret['commit']==self.run['retention'].name and
                set(gate['receipts'])==set(ret['models'])==set(e.ret['models']) and len(ret['models'])==12, 'shared receipts')
        self.ret_seals = ret['models']
        self.historic = self.read(self.run['ar2']/'results.json', e.r2['sha256']['results.json'])
        require(self.historic['seeds']==list(SEEDS), 'archived seed order')

    def paired(self, key):
        s,d,a = key
        name = tag(key)+'-D'
        e = self.ev
        b = e.b4['models'][name]
        src = self.run['b4']/'models'/name/'scores.npz'
        codec = self.run['ar2']/'models'/(name+'.npz')
        meta = self.read(codec.with_suffix('.json'))
        require(meta['cell']==name and meta['commit']==e.r2['execution_commit'] and
                meta['views']==e.r2['views'] and meta['weight_sha256']==b['checkpoint_sha256'] and
                meta['b4_scores_sha256']==b['scores_sha256'] and meta['config_sha256']==e.r2['config_sha256'] and
                meta['paired_sha256']==e.r2['paired_feature_sha256'] and meta['cutoffs']==b['cutoffs'], 'D cell identity')
        self.seal(src,b['scores_sha256'])
        digest = self.seal(codec,meta['artifact_sha256'])
        if s in SHARED:
            require(digest==e.ret['inputs']['models'][tag(key)]['ar2_sha256'], 'shared A-R2 identity')
        with np.load(src,allow_pickle=False) as base, np.load(codec,allow_pickle=False) as z:
            for f in (base,z):
                same_ids(f['cal_indices'],self.cal)
                same_ids(f['dev_indices'],self.dev)
            cal = checked(base['calibration'],(400,))
            raw = checked(base['original'],(len(self.dev),))
            pair = checked(z['scores'][[0,2]],(2,len(self.dev)))
            require(np.array_equal(cal,z['calibration']) and np.array_equal(raw,pair[0]) and
                    np.sort(cal)[[-21,-5]].tolist()==b['cutoffs'], 'B4 / A-R2 scores')
        cut = np.sort(cal)[-21]
        selected = pair[:,self.ix]
        ref = self.historic['panels'][str(N)]['absolute']
        for view,block in zip(VIEWS,selected):
            for role,values in zip(ROLES,block):
                p = ref[f'{d}/{a}/fixed0.05/{view}/{role}']['by_seed'][SEEDS.index(s)]
                require(abs(p-(values>cut).mean())<1e-12, 'A-R2 per-seed decision')
        self.endpoints.append(dict(model=name,threshold=float(cut),b4_sha256=b['scores_sha256'],
                                   ar2_sha256=digest,checkpoint_reference=b['checkpoint_sha256']))
        return cal,pair,decisions(selected,cut)

    def shared(self,key,cal,pair):
        label = tag(key)
        folder = self.run['ar7']/'models'/label
        ref = self.ev.r7['models'][label]
        info = self.read(folder/'complete.json',ref['seal'])
        require(info['tag']==label and info['conditions']==self.ev.r7['conditions'] and
                info['commit']==self.run['ar7'].name and info['unchanged'] and
                info['checkpoint_sha256']==ref['checkpoint_sha256'], 'T0 receipt')
        ids, scores, flags = [],[],[]
        for p in info['files']:
            path = folder/p['name']
            self.seal(path,p['sha256'])
            with np.load(path,allow_pickle=False) as z:
                x = checked(z['logits'][:,0],(p['n'],))
                ids.append(z['rows'])
                scores.append(x)
                flags.append(z['decisions'][:,0,0])
            self.chunk_count += 1
        same_ids(np.concatenate(ids),np.r_[self.cal,self.dev])
        t0 = np.concatenate(scores)
        cut = np.sort(cal)[-21]
        require(np.array_equal(t0,np.r_[cal,pair[0]]) and np.array_equal(t0>cut,np.concatenate(flags)), 'T0 / B4')
        folder = self.run['retention']/'models'/label
        meta = self.read(folder/'complete.json',self.ret_seals[label])
        require(meta['tag']==label and meta['conditions']==list('UPC') and meta['unchanged'] and
                meta['commit']==self.run['retention'].name and meta['state_sha256']==ref['state_sha256'] and
                meta['checkpoint_sha256']==ref['checkpoint_sha256'] and
                meta['sha256']==self.ev.ret['models'][label]['sha256'], 'A receipt')
        path = folder/'paired.npz'
        self.seal(path,meta['sha256'])
        with np.load(path,allow_pickle=False) as z:
            same_ids(z['dev'],self.dev)
            same_ids(z['cal_ids'],self.cal)
            logits = checked(z['scores'],(len(self.dev),3))
            require(np.array_equal(z['calibration'],cal) and np.array_equal(z['raw'],pair[0]) and
                    np.array_equal(logits[:,0],pair[1]), 'A original or U')
        return decisions(logits.T[:,self.ix],cut)

    def load(self):
        self.admit()
        err = np.empty((S,2,2,2,3,N),bool)
        upc = np.empty((len(SHARED),2,2,3,3,N),bool)
        for i,j,k in product(range(S),range(2),range(2)):
            key = SEEDS[i],DIRS[j],ARMS[k]
            cal,pair,err[i,j,k] = self.paired(key)
            if SEEDS[i] in SHARED:
                upc[i,j,k] = self.shared(key,cal,pair)
        require(self.chunk_count==336,'A-R7 T0 shards')
        verify_arrays(err,upc,self.ev)
        return err,upc
