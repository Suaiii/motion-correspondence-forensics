"""CPU cached-event mechanism pilot. Cache: torch dict x[B,T,N,5], rows list."""
import argparse,json,torch,random,hashlib,time
from pathlib import Path
from experts import TemporalExperts
p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('output');p.add_argument('--epochs',type=int,default=30);a=p.parse_args()
torch.set_num_threads(2)
d=torch.load(a.cache,map_location='cpu',weights_only=False);x=d['x'].float();rows=d['rows']
assert len(x)==len(rows) and x.ndim==4 and len(x)>0 and torch.isfinite(x).all()
assert {r['condition'] for r in rows}==set(['fps24_dupdrop', 'fps30_dupdrop', 'original', 'scale0.5', 'scale0.75', 'scale1.25', 'x264_crf23_bf0', 'x264_crf23_default', 'x264_crf28_bf0', 'x264_crf28_default', 'x264_crf33_bf0', 'x264_crf33_default', 'x264_crf38_bf0', 'x264_crf38_default', 'x265_crf28_default'])
anc=sorted({r['ancestor_id'] for r in rows});assert all(anc) and len(anc)==24
anc.sort(key=lambda z:hashlib.sha256(z.encode()).hexdigest());train=set(anc[:16]);cal=set(anc[16:20]);test=set(anc[20:])
clean='original';seen={clean,'x264_crf23_default','x264_crf28_default'}
lookup={(r['ancestor_id'],r['label'],r['condition']):i for i,r in enumerate(rows)}
assert len(lookup)==len(rows), 'duplicate ancestor/label/condition'
for ancestor in anc:
 assert {(r['label'],r['condition']) for r in rows if r['ancestor_id']==ancestor}=={(label,c) for label in (0,1) for c in {r['condition'] for r in rows}}
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
(out/'split.json').write_text(json.dumps(dict(train=sorted(train),calibration=sorted(cal),development_test=sorted(test))))
for seed in (17,29,43):
 for discrete in (True,False):
  for variant in ('clean','augmentation','consistency','energy'):
   torch.manual_seed(seed);m=TemporalExperts(channels=x.shape[-1],discrete=discrete,gate='energy' if variant=='energy' else 'uniform');opt=torch.optim.Adam(m.parameters(),lr=.003)
   ids=[i for i,r in enumerate(rows) if r['ancestor_id'] in train and r['condition'] in seen];assert ids
   start=time.time()
   for epoch in range(a.epochs):
    random.Random(seed+epoch).shuffle(ids)
    for i in ids:
     r=rows[i];ci=lookup[(r['ancestor_id'],r['label'],clean)];y=torch.tensor([float(r['label'])]);b=m(x[i:i+1] if variant!='clean' else x[ci:ci+1]);loss=torch.nn.functional.binary_cross_entropy_with_logits(b,y)
     if variant=='consistency':loss=loss+(b.sigmoid()-m(x[ci:ci+1]).sigmoid()).square().mean()
     opt.zero_grad();loss.backward();opt.step()
   m.eval()
   with torch.no_grad(): scores=[float(m(v[None])[0]) for v in x]
   assert all(__import__('math').isfinite(v) for v in scores)
   calibration=sorted(scores[i] for i,r in enumerate(rows) if r['ancestor_id'] in cal and r['label']==0 and r['condition']==clean);assert len(calibration)==4
   import math
   threshold=calibration[math.ceil(.9*len(calibration))-1]
   name=f'seed{seed}_discrete{discrete}_{variant}'
   with open(out/(name+'.jsonl'),'x') as f:
    for i,r in enumerate(rows):
     if r['ancestor_id'] in train:continue
     f.write(json.dumps({**r,'score':scores[i],'logit':scores[i],'seed':seed,'variant':variant,'discrete':discrete,'threshold':threshold,'prediction':scores[i]>threshold,'split':'calibration' if r['ancestor_id'] in cal else 'development_test'})+'\n')
   (out/(name+'_run.json')).write_text(json.dumps(dict(seconds=time.time()-start,epochs=a.epochs,updates=a.epochs*len(ids),parameters=sum(p.numel() for p in m.parameters()),threshold=threshold,calibration_n=len(calibration),forwards=a.epochs*len(ids)*(2 if variant=='consistency' else 1),budget='equal updates; consistency doubles forwards',cache_sha256=hashlib.sha256(Path(a.cache).read_bytes()).hexdigest())))
   torch.save(m.state_dict(),out/(name+'.pt'))
