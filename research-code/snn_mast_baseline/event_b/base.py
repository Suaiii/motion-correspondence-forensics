"""Frozen GenVideo input and atomic, fail-closed data receipts."""
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
from contextlib import contextmanager
import fcntl, json, os, shutil, sys, tempfile

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'config.json').read_text())
ROOT = Path('/root/autodl-tmp/cvpr27')
DATA = ROOT/'runs'/CFG['batch']/'data'
N3 = ROOT/'runs/r016_training_20261201/n3/manifest.jsonl'
XC = ROOT/'cache/xclip-base-patch16-d6184e3'
LOCK = ROOT/'runs/r016_training_20261201/gpu.lock'
SECTIONS = ('train','calibration','development_test')
DEV = SECTIONS[2]
COMMIT = os.getenv('EVENT_B_COMMIT', '')

def check(ok,why):
    if not ok:
        raise ValueError(why)

def sha(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def digest(text):
    return sha256(text.encode()).hexdigest()

def room(extra=0):
    free=shutil.disk_usage(ROOT).free
    if free < CFG['minimum_free_gib']*2**30 + extra:
        raise OSError(f'STOP_CAPACITY {free} free, {extra} required above floor')
    return free

@contextmanager
def atomic(p):
    room();p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.'+p.name,delete=False) as f:
        temp=Path(f.name)
        try:
            yield f
            f.flush();os.fsync(f.fileno());f.close()
            os.replace(temp,p)
        finally:
            temp.unlink(missing_ok=True)

def jsonstr(d):
    return json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':'))

def put(p,d):
    with atomic(p) as f:
        f.write((jsonstr(d)+'\n').encode())

def read(p):
    return json.loads(p.read_bytes())

def emit(p,rows):
    with atomic(p) as f:
        for r in rows:f.write((jsonstr(r)+'\n').encode())

def lines(p):
    with p.open() as f:return list(map(json.loads,f))

@contextmanager
def exclusive(key):
    DATA.mkdir(parents=True,exist_ok=True)
    with (DATA/(key+'.lock')).open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(len(COMMIT)==40 and COMMIT.isalnum(), 'execution SHA required')
        room()
        yield

def source(row):
    return row['generator'] or row['real_source']

def manifest():
    check(sha(N3)==CFG['input_sha256'], 'N3 input hash')
    old=lines(N3)
    for key in ('sample_id','ancestor_id','expected_sha256'):
        check(len({x[key] for x in old if x[key]})==len(old)==38044, key)
    docs=[]
    for j,item in enumerate(old):
        name=source(item)
        if name=='msrvtt': continue
        check(item['split']==('train' if name in CFG['split'] else DEV), 'prior split')
        check(item['condition']=='original' and item['label']==int(name!='kinetics400'), 'label')
        check(bool(item['generator'])!=bool(item['real_source']), 'role')
        if not item['label']:
            check('youtube:'+Path(item['path']).stem[:11]==item['ancestor_id'], 'K400 key')
        row={k:item[k] or '' for k in ['path','sample_id','ancestor_id','generator','real_source','expected_sha256']}
        docs.append(dict(row,n3_index=j,label=item['label']))
    check(Counter(map(source,docs))==CFG['counts'], 'N3 counts')
    return docs

def pick(samples, key, n):
    return sorted(samples,key=lambda r:digest(key+r['sample_id']))[:n]

def pilots(docs):
    groups=defaultdict(list)
    for r in docs:groups[source(r)].append(r)
    out=[]
    for name in sorted(groups):
        out.extend(pick(groups[name],CFG['pilot_prefix'],24 if name in CFG['split'] else 8))
    check(len(out)==CFG['pilot_n'],'pilot')
    return out
