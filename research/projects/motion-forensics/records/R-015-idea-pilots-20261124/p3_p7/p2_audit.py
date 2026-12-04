import json,hashlib,subprocess,numpy as np
from pathlib import Path
R=Path('/root/autodl-tmp/cvpr27');O=R/'runs/prelim_p2_native_20261125';out=[]
for row in map(json.loads,(R/'runs/p1_wan_native_20261125/pairs.jsonl').open()):
 hashes=[];records=[]
 for s in [.3,.5,.7]:
  p=O/row['anchor_id']/str(s)/'result.json'
  if not p.exists():continue
  r=json.load(p.open());raw=subprocess.check_output(['ffmpeg','-v','error','-i',r['matched_V'],'-f','rawvideo','-pix_fmt','rgb24','pipe:1']);hashes.append(hashlib.sha256(raw).hexdigest());records.append(r)
 status=dict(anchor=row['anchor_id'],strengths=[r['strength'] for r in records],V_RGB_sha256=hashes,cross_strength_V_equal=len(hashes)==3 and len(set(hashes))==1,finite=all(r['finite'] for r in records),steps_correct=all(len(r['timesteps'])==int(50*r['strength']) for r in records),FFV1_equal=all(r['FFV1_RGB_roundtrip_equal'] for r in records))
 out.append(status);print(row['anchor_id'],status['cross_strength_V_equal'],flush=True)
(O/'GENERATION_AUDIT.json').write_text(json.dumps(dict(completed=sum(len(r['strengths']) for r in out),sources=out),indent=2))
