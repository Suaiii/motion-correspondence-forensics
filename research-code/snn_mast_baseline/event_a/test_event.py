"""CPU engineering checks. No server, model archive, dev data, CUDA or cache polling."""
import contextlib
import io
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from common import (CFG, CELLS, HERE, digest, free, lock_new, pin, read, sha, write)
from cache import (Cache, DEV, VIEWS, publish, verify_output, validate_rows, view_paths)
from event_model import Detector, EventDetector, build, encode, fire, history
from engine import (configure, cursor, gradient_check, load_checkpoint, make_identity,
                    model_hash, plan, predict, probe, terminal_check, train)

CPU = torch.device('cpu')
SMALL = dict(CFG, train_per_class=5,train_n=10,calibration_real=2,development_real=2,development_pika=1,
             epochs=2,micro=2,batch=4,tail=2,pilot=8,visits=20,steps_per_epoch=3,steps=6,
             checkpoint_interval=2,log_interval=1,network=dict(CFG['network'],width=16,channel_width=2,depth=2))


def features(n, side=14):
    x = torch.rand(n,8,7,side,side, generator=torch.Generator().manual_seed(40))
    x[:,0] = 0
    x[:,1,4] = 0
    return x


def rows():
    group = [('train','kinetics400',5),('train','pika',5),('calibration','kinetics400',2),
             (DEV,'kinetics400',2),(DEV,'pika',1),(DEV,'Crafter',2)]
    out = []
    for split,source,n in group:
        for _ in range(n):
            i = len(out)
            real = source=='kinetics400'
            out.append(dict(sample_id=f'片-{i}',ancestor_id=f'a{i}',split=split,label=int(not real),
                            condition='clean',real_source=source if real else '',generator='' if real else source,
                            expected_sha256=digest(str(i).encode())))
    return out


def fixture(folder, view='clean', *, change=None):
    selected = rows()
    if view!='clean':
        selected = [r for r in selected[::-1] if r['split']==DEV]
    if view.startswith('scale'):
        selected = selected[::2]
    selected = [dict(r,condition=view) for r in selected]
    n = len(selected)
    data = dict(rows=selected,residual=features(n),video=torch.zeros(n,512),trajectory=torch.zeros(n,16))
    if change:
        change(data)
    pt,ready = view_paths(view,folder)
    torch.save(data,pt)
    write(ready,dict(sha256=sha(pt),commit='b'*40,verified=True,n=n))
    return pt,ready


def identical(test, x, y):
    if isinstance(x,torch.Tensor):
        test.assertTrue(torch.equal(x,y))
    elif isinstance(x,(list,tuple,dict)):
        test.assertEqual(len(x),len(y))
        for key in (x.keys() if isinstance(x,dict) else range(len(x))):
            identical(test,x[key],y[key])
    else:
        test.assertEqual(x,y)


class Neurons(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def test_forward_backward_at_all_bins(self):
        q = torch.tensor([-2.,0.,.0001,.4999,.5,.5001,1.49,1.5,2.5,3.5,3.9999,4.,4.1],requires_grad=True)
        weight = torch.arange(1.,1+len(q))
        for discrete in (True,False):
            s = fire(q,discrete)
            expected = torch.tensor([0,0,0,0,1,1,1,2,3,4,4,4,4])/4 if discrete else q.detach().clamp(0,4)/4
            self.assertTrue(torch.equal(s,expected))
            g, = torch.autograd.grad(s,q,weight)
            self.assertTrue(torch.equal(g,(weight/4)*((q>0)&(q<4))))
        z = q.detach().clone().div(2).requires_grad_()
        for cell in ('SD','SC','SF'):
            net = build(17,cell,SMALL)
            self.assertTrue(torch.equal(net.activate(z),fire(z,cell=='SD')))
            block = net.activate_block(z)
            self.assertTrue(torch.equal(block,fire(2*z,cell!='SF')))
            self.assertTrue(torch.equal(torch.autograd.grad(block,z,weight)[0],weight*((z>0)&(z<2))/2))

    def test_reset_and_membrane_against_scalar_recursion(self):
        pulses = [[0,0,0,.74,.74,.74,.74,.74],[1.2]*8,[2.,0.,0.,0.,0.,0.,0.,0.],
                  [3.,1.5,.75,.375,.1875,0.,0.,0.],[-1.,0.,.5,1.5,2.5,3.5,4.,5.]]
        x = torch.tensor(pulses,dtype=torch.float64)[:,:,None,None,None,None].expand(-1,-1,7,1,1,1)
        for arm in ('SD','SC'):
            net = build(17,arm,SMALL).double()
            for reset in ('output','none','discrete','continuous'):
                net.reset_mode = reset
                s,p = net.input_dynamics(x,trace=True)
                for i,seq in enumerate(pulses):
                    u = 0.
                    for j,value in enumerate(seq):
                        u = value+.5*u
                        d = max(0,min(4,math.floor(u+.5)))/4
                        c = max(0,min(4,u))/4
                        y = d if arm=='SD' else c
                        u -= {'none':0,'output':y,'continuous':c,'discrete':d}[reset]
                        self.assertAlmostEqual(s[i,j,0,0,0,0].item(),y)
                        self.assertAlmostEqual(p[i,j,0,0,0,0].item(),u)
                self.assertTrue(torch.equal(s,net.input_dynamics(x)))

    def test_reset_backprop_through_history(self):
        for arm in ('TD','TC'):
            net = build(17,arm,SMALL).double()
            x = torch.ones((1,4,7,1,1,1),dtype=torch.float64,requires_grad=True)
            s = net.input_dynamics(x)
            g, = torch.autograd.grad(s[0,-1,0].sum(),x)
            self.assertEqual(g[0,:,0].flatten().tolist(),[.25*(.5*.75)**n for n in (3,2,1,0)])

    def test_history_range_causality_and_diff2(self):
        a = torch.tensor([[.2,.5],[.5,.5],[.8,.5]])
        torch.testing.assert_close(history(a)[:,1],torch.tensor([.575,.5,.425]))
        c = torch.tensor([[.2,.6,.5]],requires_grad=True)
        z = history(c)
        self.assertAlmostEqual(z[0,2].item(),.525)
        torch.testing.assert_close(torch.autograd.grad(z[0,2],c)[0],torch.tensor([[-.125,-.125,1.25]]))
        x = features(2)[:,:,:5]
        s,t = encode(x,'S'),encode(x,'T')
        self.assertTrue(torch.equal(s[:,:2],t[:,:2]) and torch.equal(s[:,2,4],t[:,2,4]))
        self.assertFalse(t[:,0].any())
        self.assertTrue(torch.equal(t[:,1,4],torch.full_like(t[:,1,4],torch.tensor(-4.).sigmoid())))
        tail = x.clone()
        tail[:,5:] = 2e6
        self.assertTrue(torch.equal(encode(tail,'T')[:,:5],t[:,:5]))
        self.assertTrue(((t>=0)&(t<=1)).all() and (t!=s).any())
        const = torch.full_like(x,2.)
        const[:,0]=0
        const[:,1,4]=0
        self.assertTrue(torch.equal(encode(const,'T'),encode(const,'S')))
        grid = features(2)
        for cell in CFG['main']:
            self.assertTrue(torch.equal(build(17,cell,SMALL).grid(grid)[:,:,5:],grid[:,:,5:]))

    def test_original_logits_and_legacy_gradients(self):
        for discrete in (False,True):
            torch.manual_seed(43)
            old = Detector(True,discrete,**CFG['network']).eval()
            new = EventDetector('O',discrete,discrete,'output',legacy=True,**CFG['network']).eval()
            new.load_state_dict(old.state_dict(),strict=True)
            x = features(1)
            y = old.auxiliary_head(old.temporal_features(x)[0]).squeeze(-1)
            actual = new(x)
            torch.testing.assert_close(y,actual,rtol=0,atol=0)
            torch.testing.assert_close(torch.autograd.grad(y,old.event_scale)[0],
                                       torch.autograd.grad(actual,new.event_scale)[0],rtol=1e-5,atol=1e-7)
            normal = build(43,'OD' if discrete else 'SF').eval()
            if discrete:
                self.assertTrue(torch.equal(normal(x),actual))

    def test_full_arm_gradients_and_same_initialization(self):
        identities = set()
        for arm in CFG['main']+CFG['reference']:
            model = build(17,arm)
            self.assertEqual(len(model.blocks),8)
            identities.add(model_hash(model))
            s,obs = model(features(1),True)
            F.binary_cross_entropy_with_logits(s,torch.zeros_like(s)).backward()
            gradient_check(model)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad))
            a = obs['levels']*4
            self.assertEqual(torch.equal(a,a.round()),arm[1]=='D')
        self.assertEqual(len(identities),1)
        self.assertNotIn(model_hash(build(29,'OD')),identities)

    def test_real_schedule_without_scores(self):
        self.assertEqual(len(set(CELLS)),24)
        clean = SimpleNamespace(train=torch.arange(12000),y=torch.tensor([0.,1.]*6000),
                                rows=[dict(sample_id=str(i)) for i in range(12000)])
        orders = set()
        for seed in CFG['seeds']:
            g,o = plan(clean,seed)
            self.assertEqual((len(g),sum(map(len,g)),sum(len(t)==32 for t in g)),(1880,120000,10))
            self.assertEqual(set(len(t) for t in g),{32,64})
            self.assertTrue(all(len(t)==32 for t in g[187::188]))
            self.assertEqual(cursor(CFG,len(g)),120000)
            self.assertEqual(o,plan(clean,seed)[1])
            orders.add(tuple(o))
        self.assertEqual(len(orders),3)


class Pipeline(unittest.TestCase):
    def setUp(self):
        configure()
        tmp = TemporaryDirectory(dir=os.environ.get('EVENT_A_TEST_DIR',str(HERE)))
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.pt, self.ready = fixture(self.tmp)
        self.clean = Cache('clean',self.tmp,cfg=SMALL)
        self.groups,order = plan(self.clean,17,SMALL)
        self.identity = make_identity(dict(commit='a'*40,config_sha256='c'*64),17,'OD',self.clean,build(17,'OD',SMALL),order)

    def test_invalid_roles_hash_shape_condition_padding_and_join(self):
        for field,val in [('generator','pika'),('sample_id','片-1'),('label',1),('ancestor_id','a10'),
                          ('condition','original'),('split','reserved'),('expected_sha256','xyz')]:
            data = rows()
            data[0][field]=val
            with self.assertRaises(ValueError):
                validate_rows(data,'clean',SMALL)
        for fn in (lambda d:d['rows'][0].update(expected_sha256='9'*64),
                   lambda d:d.update(video=d['video'].double()),
                   lambda d:d['residual'][:,1,4].fill_(1),lambda d:d['residual'][:,3,2].fill_(float('nan'))):
            fixture(self.tmp,'crf32',change=fn)
            with self.assertRaises(ValueError):
                Cache('crf32',self.tmp,clean=self.clean,cfg=SMALL)
        w = read(self.ready)
        for bad in (dict(verified=False),dict(sha256='0'*64),dict(n=4)):
            write(self.ready,{**w,**bad})
            with self.assertRaises(ValueError):
                Cache('clean',self.tmp,cfg=SMALL)

    def test_resume_exact_then_all_four_frozen_outputs(self):
        def run(name, stop=None):
            folder = self.tmp/name
            folder.mkdir(exist_ok=True)
            with contextlib.redirect_stdout(io.StringIO()):
                result=train(folder,self.clean,self.groups,build(17,'OD',SMALL),self.identity,CPU,SMALL,stop_after=stop)
            return folder,result
        continuous,ref = run('continuous')
        for n in (2,3,5):
            folder,result = run('restart',n)
            self.assertIsNone(result)
            self.assertEqual(read(folder/'latest.json')['steps'],n)
        _,final = run('restart')
        self.assertEqual(ref['state_sha256'],final['state_sha256'])
        a,b = [torch.load(root/meta['file'],weights_only=True,map_location='cpu') for root,meta in
               ((continuous,ref),(folder,final))]
        for k in ('model','optimizer','scheduler','cpu_rng'):
            identical(self,a[k],b[k])
        self.assertTrue((folder/'paired_probe.json').exists())
        self.assertEqual(read(folder/'pilot.json')['visits'],8)
        for v in VIEWS:
            if v!='clean':
                fixture(self.tmp,v)
            target = Cache(v,self.tmp,cfg=SMALL,clean=self.clean)
            self.assertEqual(len(target.ids),{'clean':7,'crf32':5,'scale320':3,'scale480':3}[v])
            net = build(17,'OD',SMALL)
            result = predict(folder,target,net,self.identity,CPU,SMALL)
            self.assertEqual(result['verified'],True)
            self.assertEqual(result['arm'],'OD')
            self.assertEqual(result['steps'],6)
            self.assertEqual(result['seed'],17)
            self.assertEqual(result['clean_sha256'],self.clean.seal['sha256'])
            self.assertEqual(verify_output(folder,target,self.identity,final),result)
            with np.load(folder/(v+'.npz'),allow_pickle=False) as file:
                want = torch.cat([net(target.x[i]).detach() for i in target.predict.split(2)]).numpy()
                self.assertEqual(file['sample_id'].tolist(),target.ids)
                self.assertEqual(file['logit'].dtype,np.float32)
                np.testing.assert_array_equal(file['logit'],want)
        with self.assertRaises(ValueError):
            load_checkpoint(folder,dict(self.identity,arm='SC'),net,CPU,cfg=SMALL)
        with (folder/final['file']).open('ab') as f:
            f.write(b'broken')
        with self.assertRaises(ValueError):
            terminal_check(folder,self.identity,SMALL,deep=True)

    def test_no_signal_stops_before_training(self):
        self.clean.x.zero_()
        with self.assertRaisesRegex(ValueError,'S/T'):
            probe(build(17,'OD',SMALL),self.clean,torch.cat(self.groups[:2]),CPU,SMALL)

    def test_npz_crash_window_and_tamper(self):
        terminal = dict(steps=1880,sha256='f'*64,state_sha256='e'*64)
        pred = np.arange(len(self.clean.ids),dtype=np.float32)
        ready = self.tmp/'clean.ready.json'
        target=self.tmp/'result'
        target.mkdir()
        with patch('cache.write',side_effect=OSError('interrupt')):
            with self.assertRaises(OSError):
                publish(target,self.clean,pred,self.identity,terminal,{})
        self.assertFalse((target/ready.name).exists())
        self.assertTrue((target/'clean.npz').is_file())
        with self.assertRaises(ValueError):
            publish(target,self.clean,pred[::-1],self.identity,terminal,{})
        result = publish(target,self.clean,pred,self.identity,terminal,{})
        self.assertTrue({'verified','seed','arm','sha256','cache_sha256','clean_sha256','commit','steps'}<=result.keys())
        with self.assertRaises(ValueError):
            publish(target,self.clean,pred,self.identity,terminal,{})
        with (target/'clean.npz').open('ab') as fp:
            fp.write(b'!')
        with self.assertRaises(ValueError):
            verify_output(target,self.clean,self.identity,terminal)

    def test_stage_order_missing_views_and_inference_only(self):
        from launch import schedule
        sequence=[]
        def run(s,c,phase):
            sequence.append((s,c,phase))
        pending=schedule('all',run,lambda v:v=='scale320',sequence.append)
        self.assertEqual(sequence[:6],[(17,c,'train') for c in CFG['main']])
        self.assertEqual(sequence[6:12],[(17,c,'clean') for c in CFG['main']])
        self.assertEqual(sequence[12],'first6')
        self.assertEqual(sequence[-24:],[(s,c,'scale320') for s,c in CELLS])
        self.assertEqual(len(sequence),73)
        self.assertEqual(pending,['crf32','scale480'])
        sequence.clear()
        self.assertEqual(schedule('crf32',run,lambda _:True,sequence.append),[])
        self.assertEqual(sequence,[(s,c,'crf32') for s,c in CELLS])

    def test_miniature_matrix_and_independent_cpu_audit(self):
        import audit
        import common
        import launch
        root = self.tmp/'train'
        root.mkdir()
        source=dict(commit='a'*40,config_sha256='c'*64)
        pin(root/'a-version.json',source)
        caches = {'clean':self.clean}
        for v in VIEWS[1:]:
            fixture(self.tmp,v)
            caches[v]=Cache(v,self.tmp,clean=self.clean,cfg=SMALL)
        for v,c in caches.items():
            pin(root/f'a-{v}.json',c.summary)
        def cache(view,**kwargs):
            return Cache(view,self.tmp,cfg=SMALL,**kwargs)
        def process(seed,arm,phase):
            folder = common.model_dir(seed,arm)
            folder.mkdir(parents=True,exist_ok=True)
            net = build(seed,arm)
            groups,order = plan(self.clean,seed)
            identity = make_identity(source,seed,arm,self.clean,net,order)
            pin(folder/'identity.json',identity)
            pin(folder.parent/'a-pairing.json',{k:v for k,v in identity.items() if k!='arm'})
            if phase=='train':
                train(folder,self.clean,groups,net,identity,CPU)
            else:
                predict(folder,caches[phase],net,identity,CPU)
        with patch.dict(CFG,SMALL),patch.object(common,'TRAIN',root),patch.object(audit,'TRAIN',root), \
             patch.object(audit,'Cache',cache),patch.object(audit,'snapshot',return_value=source), \
             contextlib.redirect_stdout(io.StringIO()):
            pending=launch.schedule('all',process,lambda view:True,audit.audit)
            self.assertEqual(pending,[])
            proof=audit.audit('all')
            self.assertEqual(proof['n_models'],24)
            self.assertEqual(sum(len(z['outputs']) for z in proof['checked'].values()),96)
            bad = root/'seed29'/'SF'/'scale480.ready.json'
            write(bad,dict(read(bad),arm='TF'))
            with self.assertRaises(ValueError):
                audit.audit('scale480')

    def test_single_owner_capacity_and_pinned_inputs(self):
        with lock_new(self.tmp/'queue.lock'):
            with self.assertRaises(BlockingIOError):
                lock_new(self.tmp/'queue.lock')
        with patch('common.shutil.disk_usage',return_value=SimpleNamespace(free=(15<<30)-1)):
            with self.assertRaisesRegex(OSError,'SPACE STOP'):
                free(self.tmp)
        pin(self.tmp/'identity.json',self.identity)
        with self.assertRaises(ValueError):
            pin(self.tmp/'identity.json',dict(self.identity,seed=29))


if __name__=='__main__':
    unittest.main(verbosity=2)
