import json,subprocess,sys,time
from pathlib import Path
R=Path('/root/autodl-tmp/cvpr27');B=R/'runs/prelim_p3_p7_20261125';O=R/'runs/prelim_p2_native_20261125';rows=list(map(json.loads,(R/'runs/p1_wan_native_20261125/pairs.jsonl').open()))
for row in rows:
 for strength in [.3,.5,.7]:
  d=O/row['anchor_id']/str(strength)
  if (d/'result.json').exists():continue
  log=B/(f'p2_{row["anchor_id"]}_s{strength}.log')
  with log.open('w') as f:
   p=subprocess.run([sys.executable,str(B/'prepare_p2.py'),'--execute','--anchor',row['anchor_id'],'--strength',str(strength)],stdout=f,stderr=subprocess.STDOUT)
  status={'anchor':row['anchor_id'],'strength':strength,'returncode':p.returncode,'log':str(log),'time':time.time()}
  with (O/'BATCH_EVENTS.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
  if p.returncode:print('STOP_FAILED',status,flush=True);raise SystemExit(p.returncode)
  print('COMPLETE',status,flush=True)
