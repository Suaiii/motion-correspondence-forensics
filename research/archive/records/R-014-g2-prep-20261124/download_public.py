"""Pinned public model downloads; hash every payload before issuing receipt."""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
import json, hashlib, datetime, shutil, time
import requests
from urllib.parse import quote
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path('/root/autodl-tmp/cvpr27')
RUN = ROOT / 'runs/g2_prep_20261124'
RUN.mkdir(parents=True, exist_ok=True)
API = HfApi(token=False)

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def ranged_payload(repo, revision, kind, x, out):
    p=out/x.rfilename
    expected=getattr(x.lfs,'sha256',None) if x.lfs else None
    if p.exists() and p.stat().st_size==x.size and expected and digest(p)==expected: return p
    prefix='datasets/' if kind=='dataset' else ''
    url=f'https://hf-mirror.com/{prefix}{repo}/resolve/{revision}/{quote(x.rfilename)}'
    chunks=out/'.range-cache'/hashlib.sha256(x.rfilename.encode()).hexdigest()[:20]
    chunks.mkdir(parents=True,exist_ok=True)
    chunk_size=4*1024*1024
    def part(start):
        end=min(start+chunk_size,x.size)-1; dest=chunks/str(start)
        if dest.exists() and dest.stat().st_size==end-start+1: return dest
        for attempt in range(5):
            try:
                with requests.get(url,params={'range_start':start,'range_end':end},
                        headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},
                        stream=True,timeout=(20,60)) as r:
                    assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {start}-{end}/{x.size}', f'Unsafe HTTP range {r.status_code}'
                    with dest.with_suffix('.tmp').open('wb') as f:
                        for b in r.iter_content(1024*1024):f.write(b)
                assert dest.with_suffix('.tmp').stat().st_size==end-start+1
                dest.with_suffix('.tmp').replace(dest)
                return dest
            except Exception:
                if attempt==4: raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=12 if kind=='model' else 2) as pool:
        parts=list(pool.map(part,range(0,x.size,chunk_size)))
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.assembling')
    with tmp.open('wb') as f:
        for part_path in parts:
            with part_path.open('rb') as src:shutil.copyfileobj(src,f,8*1024*1024)
    assert tmp.stat().st_size==x.size
    if expected: assert digest(tmp)==expected, f'SHA mismatch: {x.rfilename}'
    tmp.replace(p)
    shutil.rmtree(chunks)
    return p

def download(repo, target, names=None, kind='model', revision=None):
    info = API.repo_info(repo, repo_type=kind, revision=revision, files_metadata=True)
    items = [x for x in info.siblings if names is None or x.rfilename in names]
    if names is not None: assert {x.rfilename for x in items}==set(names), 'Missing requested paths'
    if repo.startswith('Wan-AI/'):
        items.sort(key=lambda x:(0 if x.rfilename.startswith(('vae/','tokenizer/','scheduler/')) else
                                1 if x.rfilename.startswith('transformer/') else 2,x.rfilename))
    out = ROOT / target
    out.mkdir(parents=True, exist_ok=True)
    plan = {'repo': repo, 'revision': info.sha, 'started_at': stamp(),
            'files': [{'path': x.rfilename, 'size': x.size} for x in items],
            'disk_free_before': shutil.disk_usage(ROOT).free}
    (out / 'DOWNLOAD_PLAN.json').write_text(json.dumps(plan, indent=2))
    print('START', repo, len(items), sum(x.size or 0 for x in items), flush=True)
    def one(x):
        p = (ranged_payload(repo,info.sha,kind,x,out) if x.size and x.size>1024*1024 else
             Path(hf_hub_download(repo, x.rfilename, repo_type=kind,
                 revision=info.sha, local_dir=out, token=False)))
        h = hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
        assert p.stat().st_size == x.size, x.rfilename
        expected = getattr(x.lfs, 'sha256', None) if x.lfs else None
        if expected: assert h.hexdigest() == expected, x.rfilename
        print('DONE_FILE', repo, x.rfilename, flush=True)
        return {'path': x.rfilename, 'size': p.stat().st_size,
                'sha256': h.hexdigest(), 'lfs_sha256': expected}
    with ThreadPoolExecutor(max_workers=3 if kind=='model' else 8) as pool: records = list(pool.map(one, items))
    receipt = {**plan, 'files': records, 'finished_at': stamp(),
               'disk_free_after': shutil.disk_usage(ROOT).free, 'complete': True}
    (out / 'RECEIPT.json').write_text(json.dumps(receipt, indent=2))
    print('COMPLETE', repo, flush=True)

if __name__ == '__main__':
    for args in [('Jack97/CaDet', 'models/cadet/'),
                 ('timm/vit_large_patch16_dinov3.lvd1689m', 'models/dinov3_vitl16/', ['model.safetensors','config.json']),
                 ('Wan-AI/Wan2.1-T2V-1.3B-Diffusers', 'models/wan21_t2v_1.3b/')]:
        try: download(*args)
        except Exception as e:
            print('FAILED', args[0], type(e).__name__, str(e)[:500], flush=True)
