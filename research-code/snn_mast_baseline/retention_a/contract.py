"""Read-only references, private output helpers and exact Git snapshot for START A."""
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
RUN = CODE.parent
RECORDS = CODE/'research/records'
DOC = RECORDS/'2026-12-24-snn-retention/a'
PRIOR = RECORDS/'2026-12-04-snn-propagation'
CONFIG = DOC/'config.json'
OUT = RUN/'export'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path, expected=None):
    with Path(path).open('rb') as f:
        h = hashlib.file_digest(f,'sha256').hexdigest()
    check(expected is None or h == expected, f'changed file {path}')
    return h


def sealed(path,h):
    sha(path,h)
    return read(path)


def reference_path(name):
    # The live index gained the audit in 9f70bca. Check the exact 74fae9f input.
    path = RECORDS/name
    if path == DOC.parent/'README.md':
        return path.with_name('README.20261224.md')
    return path


CFG = read(CONFIG)
for file,key in CFG['references'].items():
    sha(reference_path(file),key)
CONTRACT = read(PRIOR/'joint-ab/ROUND_TRANSFER_20261215.json')
REF = read(PRIOR/'joint-ab/ar5-b9/B4_D_REFERENCE.json')['endpoints']
R2 = read(PRIOR/'mechanism-a/AR2_FINAL_RECEIPT_20261216.json')
R7 = read(PRIOR/'mechanism-a/ar7/receipt.json')
S = CONTRACT['read_only']
B4 = Path(S['input_run'])
A2 = Path(CONTRACT['AR2']['output_run'])
SEEDS,DIRS,ARMS,COND = (tuple(CFG[k]) for k in ['seeds','train','arms','conditions'])
CELLS = list(itertools.product(SEEDS,DIRS,ARMS))
ROLES = ('real','HunyuanVideo','Wan2.1')
PARTS = ('train','calibration','development_test')
FIELDS = ('l1','changed','u_zero','donor_zero','u_sat','donor_sat','sum_u','sum_donor','signed','up','down')
STEPS = 7*14*14
check((SEEDS,DIRS,ARMS,COND)==((101,103,107),('H','W'),('i1d1','i1d0'),('U','P','C')) and
      CFG['dev']==[989,993] and CFG['strict_greater_ranks']==[21,5] and not CFG['training'], 'contract')


def label(cell):
    return '-'.join(map(str,cell))


def space():
    remaining = shutil.disk_usage(RUN).free
    check(remaining > 512*1024**2, f'stop, insufficient free disk {remaining}')
    return remaining


def validate_snapshot():
    check(CODE.name=='code' and Path.cwd()==Path(CFG['project']) and
          RUN.parent==Path(CFG['run']).resolve(), 'cloud path')
    archive = RUN/'code.tar'
    with tarfile.open(archive) as tar:
        check(tar.pax_headers['comment']==RUN.name, 'commit')
        members = {m.name for m in tar if m.isfile()}
        check(members=={str(f.relative_to(CODE)) for f in CODE.rglob('*') if f.is_file()},'archive membership')
        for name in members:
            check(tar.extractfile(name).read()==(CODE/name).read_bytes(), name)
    sha(S['helper'],S['helper_sha256'])
    return dict(commit=RUN.name,base=CFG['base'],branch=CFG['branch'],tar_sha256=sha(archive),
                config_sha256=sha(CONFIG),prereg_sha256=sha(DOC/'PREREG.md'),files=len(members))


def atomic(path, write, binary=False):
    check(CODE.name=='code' and RUN in path.resolve().parents and CODE not in path.resolve().parents,'private output')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.partial')
    with tmp.open('xb' if binary else 'x') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def report(path,obj):
    atomic(path,lambda f:json.dump(obj,f,allow_nan=False,indent=2,default=lambda x:x.item()))


def table(name,rows):
    def writer(f):
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    path = OUT/(name+'.csv')
    atomic(path,writer)
    return dict(rows=len(rows),sha256=sha(path))


def same(found,expected,key):
    a = np.asarray(found)
    check(a.ndim==1 and a.dtype.kind in 'iu' and np.array_equal(a,expected) and len(set(a))==len(a),key)


def sources():
    h = R7['inputs']['input_hashes']
    entries = sealed(B4/'views.json',h['views_sha256'])['rows']
    views = {v['row']:v for v in entries}
    parts = {k:np.array(sorted(i for i,v in views.items() if v['split']==k)) for k in PARTS}
    check(len(entries)==len(views)==4576 and [len(x) for x in parts.values()]==[1197,400,2979],'split coverage')
    return views,parts


def training(views,parts,d):
    ids = np.array([i for role in ('real',CONTRACT['target'][d]) for i in parts['train'] if views[i]['role']==role])
    check(len(ids)==798 and [views[i]['label'] for i in ids]==[0]*399+[1]*399 and
          len(set(ids))==798 and len({views[i]['ancestor_id'] for i in ids})==399,'training only')
    return ids


def layout(n,views,parts):
    panel = S['source_index'][str(n)]
    path = Path(S['panel_path'])/panel['file']
    sha(path,panel['sha256'])
    ids = np.load(path,allow_pickle=False)
    check(ids.dtype==np.int64 and digest(ids.astype('<i8').tobytes())==panel['le_i64'] and
          np.all(np.diff(ids)>0), 'sorted global row IDs')
    key = {(views[i]['ancestor_id'],views[i]['role']):i for i in ids}
    ancestors = sorted(set(a for a,r in key))
    check(len(ids)==len(key)==3*n and len(ancestors)==n,'panel triplets')
    grid = np.array([[key[a,r] for a in ancestors] for r in ROLES])
    dev = parts['development_test']
    local = np.searchsorted(dev,grid)
    check(np.array_equal(dev[local],grid),'global-to-local row identity')
    if n==993:
        same(ids,dev,'993 panel')
    return local


def old(cell,parts):
    name = label(cell)+'-D'
    ref = REF[name]
    source = B4/'models'/name/'scores.npz'
    sha(source,ref['scores_sha256'])
    oldscore = A2/'models'/(name+'.npz')
    meta = read(oldscore.with_suffix('.json'))
    sha(oldscore,meta['artifact_sha256'])
    check(meta['cell']==name and meta['commit']==R2['execution_commit'] and meta['views']==R2['views']
          and meta['weight_sha256']==ref['checkpoint_sha256'] and meta['b4_scores_sha256']==ref['scores_sha256']
          and meta['paired_sha256']==R2['paired_feature_sha256'] and meta['config_sha256']==R2['config_sha256'],name)
    with np.load(source,allow_pickle=False) as b,np.load(oldscore,allow_pickle=False) as a:
        for f in (a,b):
            same(f['cal_indices'],parts['calibration'],'cal')
            same(f['dev_indices'],parts['development_test'],'dev')
        cal,raw = b['calibration'],b['original']
        check(np.array_equal(a['calibration'],cal) and np.array_equal(a['scores'][0],raw),'B4/A-R2 alignment')
        treated = a['scores'][2]
    check(cal.shape==(400,) and raw.shape==treated.shape==(2979,) and
          all(x.dtype==np.float32 and np.isfinite(x).all() for x in (cal,raw,treated)) and
          np.sort(cal)[[-21,-5]].tolist()==meta['cutoffs'],'archived logits')
    return cal,raw,treated


def load_cell(cell):
    tag = label(cell)
    path = RUN/'models'/tag
    seal = read(path/'complete.json')
    check(seal['commit']==RUN.name and seal['tag']==tag and seal['status']=='pass' and
          seal['inputs_sha256']==sha(RUN/'inputs.json') and seal['conditions']==list(COND) and
          seal['state_sha256']==R7['models'][tag]['state_sha256'] and seal['unchanged'] and
          seal['checkpoint_sha256']==REF[tag+'-D']['checkpoint_sha256'] and seal['fields']==list(FIELDS),tag)
    sha(path/'paired.npz',seal['sha256'])
    return np.load(path/'paired.npz',allow_pickle=False)


def bundle():
    def git(*cmd):
        return subprocess.check_output(['git',*cmd],cwd=CODE)
    head = git('rev-parse','HEAD').decode().strip()
    check(git('branch','--show-current').decode().strip()==CFG['branch'] and not git('status','--porcelain'),'branch or dirt')
    git('merge-base','--is-ancestor',CFG['base'],head)
    paths = [HERE,CONFIG,DOC/'PREREG.md',*(reference_path(f) for f in CFG['references'])]
    for f,h in CFG['references'].items():
        check(digest(git('show',CFG['base']+':research/records/'+f))==h,'base reference')
    data = git('archive',head,*[str(p.relative_to(CODE)) for p in paths])
    path = HERE/(head+'.tar')
    if not path.exists():
        path.write_bytes(data)
    check(path.read_bytes()==data,'local archive')
    print(head,digest(data),len(data))


if __name__=='__main__':
    bundle()
