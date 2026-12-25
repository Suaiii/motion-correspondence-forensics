"""Validate the B → A cache contract, and publish A → C predictions by sample_id."""
from collections import Counter
import re
import numpy as np
import torch
from common import CFG, ROOT, atomic, canonical, check, digest, free, read, sha, write

VIEWS = tuple(CFG['views'])
DEV = 'development_test'
FIELDS = ('sample_id','ancestor_id','label','split','generator','real_source','expected_sha256')
SHAPES = {'residual': (8,7,14,14), 'video': (512,), 'trajectory': (16,)}


def key(s):
    return re.sub('[^a-z0-9]', '', s.lower())


def id_hash(ids):
    return digest(canonical(list(ids)))


def view_paths(view, data):
    check(view in VIEWS, 'unsupported view')
    return data / (view+'.pt'), data / (view+'.ready.json')


def seal(view, data):
    pt, ready = view_paths(view,data)
    record = read(ready)
    check(record.get('verified') is True and type(record['n']) is int and record['n']>0 and
          isinstance(record['commit'],str) and record['commit'].strip() and
          re.fullmatch('[a-f0-9]{64}',record['sha256']) and pt.is_file(), f'B admission {view}')
    return dict(view=view,sha256=record['sha256'],commit=record['commit'],n=record['n'])


def validate_rows(rows, view, cfg=CFG, clean=None):
    known = {key(k) for k in cfg['development_sources']}
    counts, ancestors, assets, index = Counter(), {}, {}, {}
    for i,r in enumerate(rows):
        check(isinstance(r,dict) and all(k in r for k in (*FIELDS,'condition')), f'row {i} keys')
        sid, ancestor, label, split, gen, real, source_hash = (r[k] for k in FIELDS)
        check(isinstance(sid,str) and sid.strip() and '\x00' not in sid and sid not in index and
              isinstance(ancestor,str) and ancestor.strip() and isinstance(gen,str) and isinstance(real,str)
              and type(label) is int and label in (0,1) and r['condition']==view
              and split in ('train','calibration',DEV) and re.fullmatch('[0-9a-fA-F]{64}',source_hash),
              f'bad identity, condition, or duplicate at {view} row {i}')
        source = key(gen) if label else 'k400'
        if label:
            check(real=='' and split!='calibration' and
                  (source=='pika' or (split==DEV and source in known)), f'generator or split {i}')
        else:
            check(gen=='' and key(real) in ('kinetics400','k400'), f'non-K400 or fake labeled real {i}')
        check(ancestors.setdefault(ancestor,split)==split and assets.setdefault(source_hash.lower(),split)==split,
              f'ancestor or video crosses splits {i}')
        if view!='clean':
            check(clean is not None and sid in clean.index, f'unmatched {view} ID at {i}')
            original = clean.rows[clean.index[sid]]
            check(all(r[k]==original[k] for k in FIELDS), f'{view} identity differs at {i}')
            if view.startswith('scale'):
                check(split==DEV,'scale views must be development subsets')
        index[sid] = i
        counts[split+'/'+source] += 1
    if view=='clean':
        check(counts['train/k400']==counts['train/pika']==cfg['train_per_class'] and
              counts['calibration/k400']==cfg['calibration_real'] and
              counts[DEV+'/k400']==cfg['development_real'] and counts[DEV+'/pika']==cfg['development_pika'],
              ('unexpected split sizes',dict(counts)))
        check(any(counts[DEV+'/'+k] for k in known-{'wildscrape'}),'no named unseen generator')
    else:
        check(any(r['split']==DEV for r in rows),'empty development view')
    return index, dict(sorted(counts.items()))


def metadata(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


class Cache:
    def __init__(self, view, data=ROOT/'data', *, clean=None, cfg=CFG, tensors=True):
        self.view, self.data = view, data
        self.path, _ = view_paths(view,data)
        self.seal = seal(view,data)
        self.stamp = metadata(self.path)
        check(sha(self.path)==self.seal['sha256'], f'{view} cache SHA')
        # Only read CPU tensors and simple dictionaries. No model, code or media from B.
        archive = torch.load(self.path,map_location='cpu',weights_only=True,mmap=True)
        n = self.seal['n']
        self.rows = archive['rows']
        check(type(self.rows) is list and len(self.rows)==n,'row count')
        self.index, counts = validate_rows(self.rows,view,cfg,clean)
        for field, shape in SHAPES.items():
            x = archive[field]
            check(isinstance(x,torch.Tensor) and x.device.type=='cpu' and x.dtype==torch.float32 and
                  x.shape==(n,*shape) and not x.requires_grad, (field,'FP32 CPU tensor shape'))
            if tensors:
                for chunk in x.split(256):
                    check(torch.isfinite(chunk).all().item(),field+' nonfinite')
                    if field=='residual':
                        check(chunk[:,:,:5].amin().item()>=0 and not chunk[:,0,:5].count_nonzero().item()
                              and not chunk[:,1,4].count_nonzero().item(), 'residual sign or padding')
        self.x = archive['residual'] if tensors else None
        self.y = torch.tensor([r['label'] for r in self.rows],dtype=torch.float32)
        self.train = self.indices(('train',))
        self.predict = self.indices(('calibration',DEV) if view=='clean' else (DEV,))
        self.ids = [self.rows[i]['sample_id'] for i in self.predict.tolist()]
        self.summary = dict(**self.seal,counts=counts, scored=len(self.ids), id_sha256=id_hash(self.ids),
                            missing_named=[s for s in cfg['development_sources'] if s!='WildScrape' and
                                           DEV+'/'+key(s) not in counts])
        if clean is not None:
            self.summary['unpaired_clean_dev'] = sum(r['split']==DEV for r in clean.rows)-len(self.ids)
        self.unchanged()

    def indices(self,splits):
        return torch.tensor([self.index[sid] for split in splits for sid in sorted(self.index)
                             if self.rows[self.index[sid]]['split']==split],dtype=torch.long)

    def unchanged(self):
        check(metadata(self.path)==self.stamp and self.seal==seal(self.view,self.data), 'B cache changed')


def prediction_meta(identity, terminal, cache):
    return dict(verified=True, seed=identity['seed'], arm=identity['arm'], steps=terminal['steps'],
                commit=identity['commit'], cache_sha256=cache.seal['sha256'], clean_sha256=identity['clean_sha256'],
                view=cache.view, n=len(cache.ids), id_sha256=id_hash(cache.ids),
                cache_commit=cache.seal['commit'], config_sha256=identity['config_sha256'],
                checkpoint_sha256=terminal['sha256'], state_sha256=terminal['state_sha256'])


def check_npz(path, ids, logits=None):
    with np.load(path,allow_pickle=False) as z:
        check(set(z.files)=={'sample_id','logit'} and len(z.files)==2, 'NPZ fields')
        sid, score = z['sample_id'],z['logit']
        check(sid.dtype.kind=='U' and sid.shape==score.shape==(len(ids),) and sid.tolist()==ids
              and len(set(ids))==len(ids) and score.dtype==np.float32 and np.isfinite(score).all(), 'NPZ contract')
        if logits is not None:
            check(np.array_equal(score,logits),'logit round trip')


def verify_output(folder, cache, identity, terminal):
    meta = read(folder/(cache.view+'.ready.json'))
    npz = folder/(cache.view+'.npz')
    required = prediction_meta(identity,terminal,cache)
    check(all(meta[k]==v for k,v in required.items()) and meta['verified'] is True and
          type(meta['seed']) is int and sha(npz)==meta['sha256'], 'stale output '+str(npz))
    check_npz(npz,cache.ids)
    return meta


def publish(folder, cache, logits, identity, terminal, timing):
    free(folder, 16 << 20)
    cache.unchanged()
    ids = cache.ids
    check(logits.dtype==np.float32 and logits.shape==(len(ids),) and np.isfinite(logits).all(),'invalid predictions')
    meta = prediction_meta(identity, terminal, cache)
    ready = folder/(cache.view+'.ready.json')
    path = folder/(cache.view+'.npz')
    check(not ready.exists(), 'a complete prediction already exists')
    if path.exists():  # Recover a crash between NPZ and ready, never replace unequal output.
        check_npz(path,ids,logits)
    else:
        atomic(path,lambda f:np.savez(f,sample_id=np.asarray(ids,dtype=np.str_),logit=logits))
        check_npz(path,ids,logits)
    cache.unchanged()
    write(ready,dict(**meta,sha256=sha(path),timing=timing))
    return verify_output(folder,cache,identity,terminal)
