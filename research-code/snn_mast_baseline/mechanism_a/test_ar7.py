"""Synthetic A-R7 preflight. Run with the baseline directory on PYTHONPATH, no data access."""
from fractions import Fraction
import unittest
import numpy as np
import torch
from ar5_recheck import Comparisons
from ar6_replay import validate_t0
from ar6_stats import cut_draws, operating
from ar6_verify import metrics
from ar7_check_signal import audit_guard
from ar7_core import ARMS, CFG, CONDITIONS, LAYERS, indices, negative
from ar7_head import decompose
from ar7_signal import guard, summarize
from ar7_stats import matched, screen, transfers
from ar7_trace import PrefixDetector, compact, naive, order, replay
import ar7_snapshot, ar7_verify


torch.set_num_threads(1)


def make(discrete,integrate=True):
    return PrefixDetector(integrate,discrete,width=16,channel_width=20,depth=8,block_scale=2.).eval().requires_grad_(False)


def predict(arm,model,batch):
    z,_ = model.temporal_features(batch)
    return model.auxiliary_head(z).flatten(),None


class Prefix(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7103)
        self.x = torch.randn(3,8,7,3,2,2)

    def test_orders_all_targets(self):
        literal = dict(T0=['','0','01','012','0123','01234','012345','0123456'],
                       N=['','0','01','021','0132','01243','012354','0123465'],
                       Nlate=['','0','01','012','0123','01243','012354','0123465'],
                       F=['','0','01','012','0123','02134','013245','0124356'])
        for mode in CONDITIONS:
            for t in range(8):
                self.assertEqual(order(mode,t),list(map(int,literal[mode][t])))
                self.assertEqual(sorted(order(mode,t)),list(range(t)))
        for mode,t in [('bad',1),('N',8),('F',-1)]:
            with self.assertRaises(ValueError):
                order(mode,t)

    def test_identity_no_integration_and_constant(self):
        for discrete in (False,True):
            for enabled in (False,True):
                m = make(discrete,enabled)
                for x in (self.x,self.x[:,:1].expand_as(self.x)):
                    base=replay(m,x,'T0')
                    self.assertTrue(torch.equal(m.input_dynamics(x),base['activation']))
                    for mode in CONDITIONS[1:]:
                        got=replay(m,x,mode,base)
                        self.assertTrue(all(torch.equal(got[k],v) for k,v in naive(m,x,mode).items()))
                        if not enabled or x.stride(1)==0:
                            self.assertTrue(torch.equal(got['activation'],base['activation']))

    def test_scalar_and_soft_reset(self):
        x = self.x.round(decimals=2).double()
        for discrete in (False,True):
            m = make(discrete).double()
            base=replay(m,x,'T0')
            for mode in CONDITIONS:
                z=base if mode=='T0' else replay(m,x,mode,base)
                for t in range(8):
                    u=0.
                    for j in [*order(mode,t),t]:
                        history=u
                        v=float(x[1,j,5,0,1,1])+u/2
                        a=min(4,max(0,np.floor(v+.5) if discrete else v))/4
                        u=v-a
                    for name,val in [('history',history),('v',v),('activation',a),('u',u)]:
                        self.assertEqual(z[name][1,t,5,0,1,1].item(),val)

    def test_no_future_mix_or_chaining(self):
        for discrete in (False,True):
            m=make(discrete)
            m.log_tau.copy_(torch.linspace(-.2,.3,7))
            m.log_threshold.copy_(torch.linspace(-.3,.2,7))
            x=self.x
            base=replay(m,x,'T0')
            for mode in CONDITIONS[1:]:
                z=replay(m,x,mode,base)
                oracle=naive(m,x,mode)
                self.assertTrue(all(torch.equal(z[k],oracle[k]) for k in z))
                self.assertFalse(torch.equal(z['activation'],base['activation']))
                for t in range(8):
                    changed=x.clone()
                    changed[:,t+1:]=100*torch.randn_like(changed[:,t+1:])
                    changed[1:]=-999.
                    new=replay(m,changed,mode,replay(m,changed,'T0'))
                    self.assertTrue(all(torch.equal(new[k][0,:t+1],z[k][0,:t+1]) for k in z))
            self.assertTrue(all(torch.equal(base[k],v) for k,v in replay(m,x,'T0').items()))
            with self.assertRaises(ValueError):
                replay(m,x,'N')

    @torch.inference_mode()
    def test_full_path_signal_and_readout(self):
        for discrete in (False,True):
            model=make(discrete)
            arm='i1d1' if discrete else 'i1d0'
            state={k:v.clone() for k,v in model.state_dict().items()}
            batch=torch.randn(8,8,7,14,14)
            native=predict(arm,model,batch)[0]
            z=compact(model,predict,arm,batch,native,[0.,.5],pilot=True)
            self.assertTrue(all(torch.equal(state[k],v) for k,v in model.state_dict().items()))
            self.assertEqual(z['mad'].shape,(8,3,8,len(LAYERS)))
            np.testing.assert_array_equal(z['logits'][:,0],native.numpy())
            np.testing.assert_array_equal(z['decisions'],z['logits'][...,None]>[0.,.5])
            for j,left in enumerate((3,5,5)):
                self.assertFalse(z['mad'][:,j,:left].any())
                self.assertFalse(z['dose'][:,j+1,:left,1].any())
            self.assertTrue(z['dose'][:,1,3:,1].any())
            pieces,off,bias,errors=decompose(z,state)
            self.assertLess(max(errors.values()),1e-5)
            tables = dict(guards=[],steps=[],layers=[])
            summarize(z,(101,'H',arm),{'cal':np.arange(8)},tables)
            self.assertEqual(len(tables['guards']),3)
            self.assertEqual(len(tables['layers']),3*len(LAYERS))
            self.assertEqual(len(tables['steps']),32)
            for col,(row,t) in enumerate(zip(tables['guards'],[3,5,5]),1):
                audit_guard(Comparisons(),row,z['gates'][:,0,t:].astype(float),z['gates'][:,col,t:].astype(float),
                            z['dose'][:,col,t:].astype(float),z['mad'][:,col-1,t:].astype(float))
            z['logits'][0,1]+=1.
            with self.assertRaises(ValueError):
                decompose(z,state)

    def test_bad_rows_and_threshold_flips(self):
        self.assertEqual(negative(np.arange(400)),4)
        for bad in ([2,1,0],[0,1,1],[0.,1.,2.],[0,1],[0,1,3]):
            with self.assertRaises(ValueError):
                indices(bad,np.arange(3),'synthetic')
        cal=np.arange(400,dtype=float)
        dev=np.array([379.,395.,396.])
        validate_t0((cal,dev),(cal,dev))
        for perturb in (1e-9,-.01,np.nan):
            with self.assertRaises(ValueError):
                validate_t0((cal,dev+perturb),(cal,dev))

    def test_guard_dose_scale_floor(self):
        x=np.zeros((20,5,3))
        x[:,:,0]=.5
        dose=np.zeros((20,5,5))
        delta=np.zeros((20,5,3))
        dose[:2,1,1]=1
        row=guard(x,x,dose,delta)
        self.assertEqual((row['range_ok'],row['dose_ok'],row['mean_floor'],row['sd_step_floors']),(1,1,1,5))
        self.assertEqual(row['changed_elements'],2)
        dose[0]=0
        self.assertFalse(guard(x,x,dose,delta)['dose_ok'])
        for level in (.001,.999):
            y=x.copy()
            y[:2,:,0]=level
            self.assertFalse(guard(x,y,dose,delta)['range_ok'])
        x[...,1]=np.arange(20)[:,None]/40
        for m,expected in [(.74,0),(.75,1),(1.32,1),(1.34,0)]:
            y=x.copy()
            y[...,1]*=m
            self.assertEqual(guard(x,y,dose,delta)['range_ok'],expected)

    def test_tie_resampling_and_deletion_intervals(self):
        import ar7_stats as stats
        rng=np.random.default_rng(1234)
        def draw(n):
            return np.vstack((np.ones(n,int),rng.multinomial(n,[1/n]*n,27))).astype(np.int32)
        for n in (23,40,989,993):
            w,cw,sw = draw(n),draw(400),draw(3)
            for size in (1,7,10000):
                cal=rng.integers(size,size=400).astype(float)
                x=rng.integers(size,size=(3,n)).astype(float)
                y=operating(x,w,cut_draws(cal,cw))
                ref,_,_=metrics(cal,x,w,cw)
                for key,value in y.items():
                    np.testing.assert_allclose(value,ref[key],atol=1e-12,rtol=0)
                self.assertAlmostEqual(y['equal5|held'][0],float(matched(x[0],x[2])))
                if size==1:
                    self.assertEqual(matched(x[0],x[2]),Fraction(1,20))
                    self.assertEqual(y['0.05|fixed|held'][0],0.)
                    self.assertEqual(y['auroc|held'][0],.5)
            cells={cell:{'pair':rng.normal(size=len(w))} for cell in stats.CELLS}
            out=[]
            stats.aggregate(n,'T0-N',cells,sw,out,True)
            rows={(str(n),'T0-N',v['source'],v['arm'],'pair'):v for v in out}
            ar7_verify.check_summary(n,'T0-N',cells,sw,rows,Comparisons(),True)
            self.assertFalse(rows)

    def test_exchange_and_screen(self):
        x = np.array([[1.,0,1,0],[0,1,1,0],[1,1,1,0]])
        y = np.array([[0.,1,1,0],[1,1,1,0],[0,0,0,1]])
        rows,flags = [],{}
        transfers(dict(contrast='T0-N',arm='i1d1',source='H'),x,y,[.5,1],np.ones((1,4),int),rows,flags)
        self.assertEqual([(r['gain'],r['loss']) for r in rows[:3]],[(1,1),(0,1),(3,1)])
        self.assertEqual(sum(r['left'] for r in rows[3:]),0)
        valid={a:{k:dict(dose=18,scale=18,valid=True) for k in CONDITIONS[1:]} for a in ARMS}
        net={k:np.zeros((3,2),int) for k in ('fpr','seen','held')}
        net['held'][0,0]=1
        net['fpr'][2,0]=14
        net['seen'][1,1]=-118
        equal={(n,a):np.full((3,2),Fraction(1 if a=='i1d1' else 0,50)) for n in (989,993) for a in ARMS}
        gate=lambda:screen(valid,equal,net,{'lo':.0001})
        self.assertTrue(gate()['passed'] and gate()['discrete_clue'])
        net['fpr'][2,0]+=1
        self.assertFalse(gate()['checks']['fixed_fpr'])
        net['seen'][1,1]-=1
        self.assertFalse(gate()['checks']['fixed_seen'])
        equal[989,'i1d1'][:]=Fraction(0)
        equal[989,'i1d1'][1]=Fraction(3,50)
        self.assertTrue(gate()['checks']['matched_macro'])
        self.assertFalse(gate()['checks']['all_omissions'])
        valid['i1d0']['N']['valid']=False
        self.assertFalse(gate()['discrete_clue'])

    def test_config_and_locks(self):
        import ar7_core as core
        self.assertEqual(core.A['bootstrap'],ar7_snapshot.CFG['contract']['A']['bootstrap'])
        for k,sha in CFG['source_digests'].items():
            core.sha(core.HERE.parent/k,sha)
        self.assertEqual(core.R6['manifest']['commit'],core.PREV.name)
        with self.assertRaises(ValueError):
            core.check_run()
        from ar6_replay import require_lock
        with self.assertRaises((ValueError,FileNotFoundError)):
            require_lock()


if __name__=='__main__':
    unittest.main()
