import sys,unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
from dialogue_mixer import train

MODES=('gelu_residual','swiglu_residual')
class NonlinearMAxisTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def make(self,mode,ds='meld',dim=8):
  torch.manual_seed(19)
  return DialogueMMMixer(MixerConfig(ds,dim=dim,heads=2 if dim==8 else 8,temporal_upgrade=True,dropout=.4,modality_dropout=.1,fusion_mode='concat',classifier_head='linear',modality_mixing='static',dynamic_modality=False,auxiliary_supervision=False,auxiliary_entropy=False,router_entropy='none',fusion_entropy='none',m_axis_variant=mode))
 def test_initial_module_output_parameters_and_rng(self):
  x=torch.randn(2,4,3,8);a=torch.ones(2,4,3,dtype=torch.bool);a[0,1,2]=False;a[1,3]=False
  for mode,delta in zip(MODES,(192,288)):
   base=self.make('full');rng=torch.get_rng_state();model=self.make(mode)
   self.assertTrue(torch.equal(rng,torch.get_rng_state()))
   self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters()),delta)
   for name,v in base.state_dict().items():self.assertTrue(torch.equal(v,model.state_dict()[name]),name)
   for b,m in zip(base.blocks,model.blocks):
    self.assertEqual(m.modality.up.weight.count_nonzero(),0)
    for training in (False,True):
     torch.manual_seed(41);expected,route=b.modality.train(training)(x,a,None);after=torch.get_rng_state()
     torch.manual_seed(41);actual,r=m.modality.train(training)(x,a,None)
     self.assertTrue(torch.equal(expected,actual));self.assertTrue(torch.equal(route,r));self.assertTrue(torch.equal(after,torch.get_rng_state()))
 def test_nonzero_formula_channel_axis_and_missing_masks(self):
  for mode in MODES:
   m=self.make(mode).blocks[0].modality.eval();torch.nn.init.normal_(m.up.weight,std=.2)
   x=torch.randn(2,4,3,8);a=torch.ones(2,4,3,dtype=torch.bool);a[0,1,2]=False;a[1,3]=False
   y,r=m(x,a,None);u=m.value(m.norm(x)*a[...,None]);t=u.transpose(-1,-2)
   latent=F.gelu(F.linear(t,m.down.weight)) if mode=='gelu_residual' else F.silu(F.linear(t,m.gate.weight))*F.linear(t,m.down.weight)
   extra=F.linear(latent,m.up.weight).transpose(-1,-2)*a[...,None]
   torch.testing.assert_close(y,(x+(r@u+extra))*a[...,None],atol=0,rtol=0)
   changed=x.clone();changed[~a]=1e4;torch.testing.assert_close(m(changed,a,None)[0],y)
   self.assertEqual(y[~a].count_nonzero(),0)
   # At the Value input, nonlinear mixing acts independently on each channel.
   v=torch.randn(1,2,3,8);v2=v.clone();v2[...,1]+=10
   torch.testing.assert_close(m.nonlinear(v)[...,0],m.nonlinear(v2)[...,0],atol=0,rtol=0)
 def test_two_step_gradients_and_all_missing(self):
  for mode in MODES:
   m=self.make(mode).blocks[0].modality.eval();a=torch.ones(2,4,3,dtype=torch.bool);x=torch.randn(2,4,3,8)
   opt=torch.optim.SGD(m.parameters(),lr=.1);old=m.mixer.weight.detach().clone()
   m(x,a,None)[0].square().sum().backward()
   self.assertGreater(m.up.weight.grad.abs().sum().item(),0)
   self.assertEqual(m.down.weight.grad.count_nonzero(),0)
   self.assertGreater(m.mixer.weight.grad.abs().sum().item(),0)
   opt.step();opt.zero_grad();self.assertFalse(torch.equal(old,m.mixer.weight))
   m(x,a,None)[0].square().sum().backward();self.assertGreater(m.down.weight.grad.abs().sum().item(),0)
   if mode=='swiglu_residual':self.assertGreater(m.gate.weight.grad.abs().sum().item(),0)
   m.zero_grad();x.requires_grad_();y,r=m(x,torch.zeros_like(a),None);self.assertEqual(y.count_nonzero(),0);y.sum().backward()
   self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()))
   self.assertTrue(torch.isfinite(x.grad).all())
 def test_real_dimensions_counts_and_cli(self):
  for ds,base in [('iemocap',2608258),('meld',2278271)]:
   for mode,delta in zip(MODES,(192,288)):
    self.assertEqual(sum(p.numel() for p in self.make(mode,ds,256).parameters()),base+delta)
  for mode in MODES:
   argv=['mm','train','--dataset','meld','--pickle','unused','--output','unused','--modality-mixing','static','--m-axis-variant',mode]
   with patch.object(sys,'argv',argv),patch.object(train,'run_training') as run:train.main()
   self.assertEqual(run.call_args.args[1].m_axis_variant,mode)

if __name__=='__main__':unittest.main()
