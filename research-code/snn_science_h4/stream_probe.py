"""CPU stream audit. JSONL input requires path, ancestor_id, label, condition.
Never derives quality signal from filename; preserves missing QP explicitly.
"""
import argparse,json,subprocess,hashlib

def probe(row):
    if not row.get('ancestor_id'): raise ValueError('missing explicit ancestor mapping')
    command=['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_frames','-of','json',row['path']]
    p=subprocess.run(command,capture_output=True,text=True)
    if p.returncode: raise RuntimeError(p.stderr[:4000])
    data=json.loads(p.stdout); frames=data.get('frames',[])
    types={k:sum(f.get('pict_type')==k for f in frames)/len(frames) for k in ('I','P','B')} if frames else {}
    qp=[f['quality'] for f in frames if 'quality' in f]
    # ffprobe quality is codec-specific, NOT guaranteed QP; retained as raw evidence only.
    return {**row,'streams':data.get('streams'),'frame_count':len(frames),'frame_type_fractions':types,'quality_raw':qp,'qp_verified':False,'side_data_present':sum(bool(f.get('side_data_list')) for f in frames),'command':command}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('output');a=p.parse_args()
    with open(a.output,'x') as out:
        for line in open(a.manifest):
            row=json.loads(line)
            try: result=probe(row)
            except Exception as e: result={**row,'error':str(e)}
            out.write(json.dumps(result)+'\n');out.flush()
