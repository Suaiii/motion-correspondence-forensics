import json,sys,collections
rows=[json.loads(l) for l in open(sys.argv[1])]
conditions={'original','x264_crf28_default','x264_crf38_default'}
selected=[]
for r in rows:
 if r['generator'] not in ('paired_O','paired_V') or r['condition'] not in conditions: continue
 if not r.get('source_video_id'): raise ValueError('null ancestor')
 selected.append({**r,'ancestor_id':r['source_video_id'],'label':int(r['generator']=='paired_V')})
if not selected: raise ValueError('no paired O/V rows')
keys=[(r['ancestor_id'],r['condition'],r['label']) for r in selected]
assert len(set(keys))==len(keys)
for ancestor,condition,label in keys: assert (ancestor,condition,1-label) in keys
with open(sys.argv[2],'x') as out:
 for r in selected: out.write(json.dumps(r)+'\n')
print(len(selected),dict(collections.Counter(r['generator'] for r in selected)))
