"""Pinned ZIP range extraction. Never accept a full-archive HTTP 200 response."""
import io, json, csv, zipfile, hashlib, time, os, struct, zlib, datetime
from pathlib import Path
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT = Path('/root/autodl-tmp/cvpr27')
RUN = ROOT / 'runs/g2_prep_20261124'
OUT = ROOT / 'data/dev_test/aigvdbench'
INVENTORY = json.loads((RUN / 'AIGVDBench_inventory.json').read_text())
REV = INVENTORY['revision']
ARCHIVES = {
 'real': 'Real/Real.zip', 'Sora': 'ClosedSource/Sora.zip',
 'Kling': 'ClosedSource/kling.zip', 'Gen3': 'ClosedSource/Gen3.zip',
 'Luma': 'ClosedSource/Luma.zip', 'Pika': 'ClosedSource/pika.zip',
 'Vidu': 'ClosedSource/vidu.zip', 'Jimeng': 'ClosedSource/Jimeng.zip',
 'HunyuanVideo': 'OpenSource/T2V/HunyuanVideo.zip',
 'Wan2.1_same_vae': 'OpenSource/T2V/Wan2.1.zip',
}

class RangeFile(io.RawIOBase):
    def __init__(self, name):
        self.path = 'AIGVDBench/' + ARCHIVES[name]
        self.size = next(f['size'] for f in INVENTORY['files'] if f['path'] == self.path)
        self.url = f'https://hf-mirror.com/datasets/AIGVDBench/AIGVDBench/resolve/{REV}/{quote(self.path)}'
        self.pos = 0
        self.session = requests.Session()
        self.transferred = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if self.pos < 0: raise ValueError('negative seek')
        return self.pos
    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos+n)
        if end <= self.pos: return b''
        if end-self.pos > 4*1024*1024:
            chunks=[]
            while self.pos < end:
                chunks.append(self.read(min(4*1024*1024,end-self.pos)))
            return b''.join(chunks)
        start = self.pos
        expected = f'bytes {start}-{end-1}/{self.size}'
        for attempt in range(6):
            try:
                with self.session.get(self.url, params={'range_start': start, 'range_end':end-1},
                     headers={'Range': f'bytes={start}-{end-1}', 'Accept-Encoding':'identity'},
                     timeout=(20, 90), stream=True) as response:
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise RuntimeError(f'Unsafe Range response {response.status_code}: {response.headers.get("Content-Range")} expected {expected}')
                    data = response.content
                if len(data) != end-start: raise IOError('short range')
                self.pos=end; self.transferred += len(data)
                return data
            except Exception:
                if attempt == 5: raise
                time.sleep(2**attempt)

def index(name):
    dest = RUN / ('zip_index_' + name + '.json')
    if dest.exists(): return json.loads(dest.read_text())
    remote = RangeFile(name)
    with zipfile.ZipFile(remote) as z:
        members = [{'name':i.filename, 'bytes':i.file_size, 'compressed':i.compress_size,
                    'crc32':i.CRC, 'offset':i.header_offset, 'compression':i.compress_type}
                    for i in z.infolist() if not i.is_dir()]
    result={'archive':remote.path,'revision':REV,'range_bytes_read':remote.transferred,'members':members}
    dest.write_text(json.dumps(result,indent=2))
    print('INDEX',name,len(members),'range_bytes',remote.transferred,'examples',[i['name'] for i in members[:3]],flush=True)
    return result

def plan():
    tests=[json.loads(l)['Video_id'] for l in (RUN/'test.jsonl').read_text().splitlines()]
    candidate_path=ROOT/'runs/g1_anchor_lock_20261121/selection/vript_candidate_table.csv'
    candidates=list(csv.DictReader(candidate_path.open()))
    sources={x['source_video_id'] for x in candidates}
    excluded=[{'video_id':v,'source_video_id':v[:11],'reason':'shared with any Vript candidate source'} for v in tests if v[:11] in sources]
    records=[]
    for name,count in [('real',600),('HunyuanVideo',200),('Wan2.1_same_vae',200)]:
        members=index(name)['members']
        byname={Path(x['name']).name:x for x in members}
        assert len(byname)==len(members), 'Ambiguous basenames'
        eligible=[v for v in tests if v[:11] not in sources and v in byname]
        assert len(eligible)>=count
        for v in eligible[:count]:
            records.append({'generator':name,'video_id':v,'source_video_id':v[:11],
                            'split_group_id':'youtube:'+v[:11], 'test_row_0based':tests.index(v),
                            'local_path':name+'/'+v,**byname[v]})
    result={'repo':INVENTORY['repo'],'revision':REV,'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'selection':'first eligible rows in pinned official Split/test.jsonl; exclude candidate sources in every arm',
            'test_sha256':hashlib.sha256((RUN/'test.jsonl').read_bytes()).hexdigest(),
            'candidate_sha256':hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
            'candidate_rows':len(candidates),'candidate_unique_sources':len(sources),'excluded':excluded,
            'closed_source_status':'blocked: numeric archive names lack verified source/test-ID mapping; not substituted by numeric sorting',
            'expected_files':len(records),'expected_payload_bytes':sum(x['bytes'] for x in records),
            'expected_compressed_bytes':sum(x['compressed'] for x in records),'files':records}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'DOWNLOAD_PLAN.json').write_text(json.dumps(result,indent=2))
    (OUT/'test.jsonl').write_bytes((RUN/'test.jsonl').read_bytes())
    print('PLAN',json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)
    return result

def extract_one(record):
    dest=OUT/record['local_path']
    if dest.exists() and dest.stat().st_size==record['bytes']:
        data=dest.read_bytes()
        if zlib.crc32(data)&0xffffffff==record['crc32']:
            return {**record,'sha256':hashlib.sha256(data).hexdigest(),'verified_zip_crc32':True}
    remote=RangeFile(record['generator'])
    remote.seek(record['offset'])
    payload=remote.read(30+len(record['name'].encode())+65535+record['compressed'])
    header=struct.unpack('<4s5H3I2H',payload[:30])
    assert header[0]==b'PK\x03\x04' and not header[2]&1, 'bad/encrypted ZIP header'
    n,e=header[-2:];raw_name=payload[30:30+n].decode('utf-8' if header[2]&0x800 else 'cp437')
    assert raw_name==record['name'] and header[3]==record['compression']
    compressed=payload[30+n+e:30+n+e+record['compressed']]
    if record['compression']==0:data=compressed
    elif record['compression']==8:data=zlib.decompress(compressed,-15)
    else:raise ValueError('unsupported ZIP compression')
    assert len(data)==record['bytes'] and zlib.crc32(data)&0xffffffff==record['crc32']
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(dest)
    return {**record,'sha256':hashlib.sha256(data).hexdigest(),'verified_zip_crc32':True}

def download():
    manifest=json.loads((OUT/'DOWNLOAD_PLAN.json').read_text())
    assert manifest['revision']==REV
    records=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,record in enumerate(pool.map(extract_one,manifest['files'])):
            records.append(record)
            if (i+1)%50==0:print('EXTRACTED',i+1,'of',len(manifest['files']),flush=True)
    receipt={**manifest,'files':records,'complete_for_selected_plan':True,
             'handoff_complete':False,'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'verification':'Per-member size and ZIP CRC32 plus SHA256 receipt; full remote ZIP SHA256 not computed'}
    (OUT/'RECEIPT.json').write_text(json.dumps(receipt,indent=2))
    print('COMPLETE_MAPPED_SUBSET',len(records),flush=True)

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--index',nargs='*');parser.add_argument('--plan',action='store_true');parser.add_argument('--download',action='store_true'); args=parser.parse_args()
    if args.index is not None:
        with ThreadPoolExecutor(max_workers=3) as pool: list(pool.map(index,args.index or list(ARCHIVES)))
    if args.plan:plan()
    if args.download:download()
