import json, pathlib, numpy as np, hashlib
root=pathlib.Path(__file__).resolve().parents[2]; r=root/'research/projects/motion-forensics/records/R-016-snn-robustness-plan-20261127'; out={}
a=[json.loads(x) for x in (r/'h1/samples.jsonl').read_text().splitlines()]; b=[json.loads(x) for x in (r/'h3/responses.jsonl').read_text().splitlines()]
out['input_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [r/'h1/samples.jsonl',r/'h3/responses.jsonl']}
out['h1_n']=len(a);out['h3_n']=len(b);out['groups']={g:len({v['split_group_id'] for v in a if v['generator']==g}) for g in sorted({v['generator'] for v in a})}
out['source_video_groups']={g:len({v['source_video_id'] for v in a if v['generator']==g}) for g in sorted({v['generator'] for v in a})}
out['duplicate_measurement_keys']=len(a)-len({(v['generator'],v['video_id'],v['condition']) for v in a})
for rows,name in [(a,'h1'),(b,'h3')]:
 o={(v['video_id'],v['condition']):v for v in rows if v['generator']=='paired_O'};v={(v['video_id'],v['condition']):v for v in rows if v['generator']=='paired_V'}
 out[name+'_unmatched']=len(o.keys()^v.keys());out[name+'_ancestor_mismatches']=sum(o[k]['split_group_id']!=v[k]['split_group_id'] for k in o.keys()&v.keys())
 def val(x):return x['response'] if name=='h3' else x['stats']['event'][0]['mean']
 base=lambda d,k:val(d[k])-val(d[(k[0],'original')])
 for c in ['original','x264_crf28_default','x264_crf38_default']:
  keys=sorted(k for k in o.keys()&v.keys() if k[1]==c);d=np.array([(val(v[k])-val(o[k])) if name=='h3' else base(v,k)-base(o,k) for k in keys]);rng=np.random.default_rng(4291)
  out[name+'_'+c]={'n':len(d),'mean':float(d.mean()),'ci95':np.quantile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[.025,.975]).tolist()}
out['event_mean_gt_0_99_fraction']=float(np.mean([x['stats']['event'][c]['mean']>.99 for x in a for c in [3,4]]))
(root/'runs/snn_independent_review_20261128/recomputed.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
