import ast,json,sys,subprocess,torch,numpy as np
from pathlib import Path
import torch.nn.functional as F
# Extract only trusted local function, never execute measurement top-level loop.
source=Path('runs/snn_h1_20261128/measure.py').read_text();tree=ast.parse(source)
func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='front')
exec(compile(ast.Module(body=[func],type_ignores=[]),'<front>','exec'))
rows=[];features=[]
for line in open(sys.argv[1]):
 r=json.loads(line)
 if r['generator'] not in ('paired_O','paired_V'):continue
 ancestor=r.get('source_video_id');assert ancestor
 raw=subprocess.check_output(['ffmpeg','-v','error','-threads','2','-i',r['path'],'-t','1','-vf','fps=8,scale=224:224:flags=bilinear','-frames:v','8','-f','rawvideo','-pix_fmt','rgb24','-'])
 arr=np.frombuffer(raw,np.uint8).reshape(-1,224,224,3);assert len(arr)==8
 e=front(arr)[3];features.append(e.permute(0,2,3,1).reshape(8,196,5))
 rows.append({**r,'ancestor_id':ancestor,'label':int(r['generator']=='paired_V')})
torch.save({'x':torch.stack(features),'rows':rows},sys.argv[2]);print(len(rows))
