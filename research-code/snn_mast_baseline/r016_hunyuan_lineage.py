"""Trace one existing development pair to upstream metadata, without inferring video conditioning from a name."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1048576),b''):h.update(buf)
    return h.hexdigest()


def lines(p):
    with p.open() as f:
        for line in f: yield json.loads(line)


def timeline(row):
    s=row['stream']; base=Fraction(s['time_base']); zero=row['window_start_pts']
    return Fraction(s['avg_frame_rate']),tuple((p-zero)*base for p in row['dense_pts'])


def stream(p):
    d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_format','-of','json',str(p)]))
    s,=d['streams']; fmt=d['format']; keys=('codec_name','pix_fmt','width','height','sample_aspect_ratio','avg_frame_rate','time_base')
    return dict(**{k:s.get(k) for k in keys},stream_tag_names=sorted(s.get('tags',{})),format_tag_names=sorted(fmt.get('tags',{})))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('qualification','manifest','split','inventory','output'):p.add_argument(k,type=Path)
    p.add_argument('commit');a=p.parse_args()
    groups=defaultdict(dict)
    for r in lines(a.qualification):
        if r.get('eligible') and r['split']=='development_test' and r['archive_role'] in ('real','HunyuanVideo'):
            groups[r['ancestor_id']][r['archive_role']]=r
    candidates=sorted((k for k,v in groups.items() if len(v)==2 and timeline(v['real'])==timeline(v['HunyuanVideo'])),
                      key=lambda k:hashlib.sha256(f'r016-Hunyuan-lineage-20261213:{k}'.encode()).digest())
    chosen=groups[candidates[0]]
    member={r['official_member'] for r in chosen.values()}
    if len(member)!=1:raise ValueError('Expected one shared official member key')
    selected=set(r['sample_id'] for r in chosen.values()); bundle={r['sample_id']:r for r in lines(a.manifest) if r['sample_id'] in selected}
    caption=[r for r in lines(a.split) if r['Video_id'] in member]; c,=caption
    if not c.get('Video_Prompts'):raise ValueError('Expected prompt record missing')
    objects={}
    for name,r in chosen.items():
        source=bundle[r['sample_id']]; media=Path(r['path']); h=sha(media)
        if h!=r['expected_sha256'] or source['official_member'] not in member: raise ValueError('Media or identity changed')
        objects[name]=dict(archive_url=source['archive_url'],sha256=h,meta=stream(media),
                           relative_pts=list(map(str,timeline(r)[1])),archive_crc32=source['member_crc32'])
    inv=json.loads(a.inventory.read_text()); filenames=[(e if isinstance(e,str) else next((e[k] for k in ('path','rfilename','filename') if k in e),'')) for e in inv['files']]
    out=dict(code_commit=a.commit,run='r016_hunyuan_lineage_20261213_v1',revision=inv['revision'],
             development_candidate_pairs_with_same_selected_pts=len(candidates),attempted_pairs=1,
             source_hashes={k:sha(getattr(a,k)) for k in ('qualification','manifest','split','inventory')},
             pair_key_sha256=hashlib.sha256(next(iter(member)).encode()).hexdigest(),
             split_keys=sorted(c),prompt_sha256=hashlib.sha256(json.dumps(c['Video_Prompts'],ensure_ascii=False).encode()).hexdigest(),
             relevant_inventory_paths=[s for s in filenames if 'hunyuan' in s.lower() or 'split_test' in s.lower() or 'readme' in s.lower()],
             assets=objects,raw_hunyuan_archive_is_t2v='/T2V/' in objects['HunyuanVideo']['archive_url'],
             source_video_input_link=None,generation_job_receipt=None,first_export_receipt=None,admitted=False)
    with a.output.open('x') as f: json.dump(out,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
