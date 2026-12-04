import json,sys,collections,statistics
rows=[json.loads(l) for l in open(sys.argv[1])]
errors=[r for r in rows if r.get('error')]
groups=collections.defaultdict(dict)
for r in rows:
 if r.get('error'): continue
 groups[(r['ancestor_id'],r['condition'])][r['label']]=r
out={'rows':len(rows),'errors':len(errors),'qp_verified_count':sum(r.get('qp_verified',False) for r in rows),'conditions':{}}
for condition in sorted({k[1] for k in groups}):
 pairs=[v for (ancestor,c),v in groups.items() if c==condition and set(v)=={0,1}]
 summary={'paired_ancestors':len(pairs),'signals':{}}
 for kind in ('I','P','B'):
  diffs=[p[1]['frame_type_fractions'].get(kind,0)-p[0]['frame_type_fractions'].get(kind,0) for p in pairs]
  summary['signals'][kind]={'mean_V_minus_O':statistics.mean(diffs) if diffs else None,'all_exact_zero':bool(diffs) and all(d==0 for d in diffs),'max_abs':max(map(abs,diffs),default=None)}
 # Stream equality is prerequisite, not proof encoder historical chain is matched.
 fields=('codec_name','profile','pix_fmt','width','height','r_frame_rate')
 summary['stream_mismatches']={f:sum(p[0]['streams'][0].get(f)!=p[1]['streams'][0].get(f) for p in pairs) for f in fields}
 out['conditions'][condition]=summary
out['interpretation']='Descriptive development audit only; no measured gate released. Historical encoder identity not inferable from codec/profile equality; QP unavailable unless independently verified. Identical frame-type fractions carry no within-condition information for predicting differential loss.'
print(json.dumps(out,indent=2))
