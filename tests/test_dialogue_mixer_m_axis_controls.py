import dataclasses,sys,unittest
from unittest.mock import patch
import torch
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
from dialogue_mixer import train

MODES=('none','identity','diagonal','off_diagonal','full')
class MAxisControlsTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(31)
 def cfg(self,mode='full',**kw):
  opts=dict(dim=8,heads=2,temporal_upgrade=True,dropout=.4,attention_dropout=.1,modality_dropout=.1,fusion_mode='concat',classifier_head='linear',modality_mixing='static',dynamic_modality=False,auxiliary_context='projection',auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',m_axis_variant=mode);opts.update(kw);return MixerConfig('meld',**opts)
 def layers(self,mode):
  torch.manual_seed(13);base=DialogueMMMixer(self.cfg());rng=torch.get_rng_state()
  torch.manual_seed(13);model=DialogueMMMixer(self.cfg(mode));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  other=dict(model.named_parameters())
  for name,p in base.named_parameters():
   if '.modality.' not in name:self.assertTrue(torch.equal(p,other[name]),name)
  return base,model
 def test_configs_and_CLI(self):
  for mode in ['bad',True]:
   with self.assertRaises(ValueError):self.cfg(mode)
  for kw in [dict(modality_mixing='dynamic'),dict(gated_static_m=True)]:
   with self.assertRaises(ValueError):self.cfg('identity',**kw)
  for mode in MODES:
   argv=['mm','train','--dataset','meld','--pickle','unused','--output','unused','--modality-mixing','static','--m-axis-variant',mode]
   with patch.object(sys,'argv',argv),patch.object(train,'run_training') as run:train.main()
   args,c=run.call_args.args;self.assertEqual(args.m_axis_variant,mode);self.assertEqual(c.m_axis_variant,mode)
 def test_routes_formula_and_initial_submatrix(self):
  x=torch.randn(2,4,3,8);mask=torch.ones(2,4,3,dtype=torch.bool);mask[0,1,2]=False;mask[1,3]=False
  for mode in MODES:
   base,model=self.layers(mode);m=model.blocks[0].modality.eval();b=base.blocks[0].modality.eval();original=b.mixer.weight.detach()
   y,route=m(x,mask,None);allowed=mask[...,None]&mask[...,None,:]
   w={'none':torch.zeros(3,3),'identity':torch.eye(3),'diagonal':torch.diag(original.diagonal()),'off_diagonal':original*(1-torch.eye(3)),'full':original}[mode]
   torch.testing.assert_close(route,w*allowed,atol=0,rtol=0)
   expected=x if mode=='none' else x+route@b.value(b.norm(x)*mask[...,None])
   torch.testing.assert_close(y,expected*mask[...,None],atol=0,rtol=0)
   if mode=='none':self.assertEqual(sum(p.numel() for p in m.parameters()),0)
   if mode=='identity':self.assertEqual(sum(p.numel() for p in m.mixer.parameters()),0)
 def test_initialization_counts_and_matching_dropout_stream(self):
  x=torch.randn(2,4,3,8);mask=torch.ones(2,4,3,dtype=torch.bool)
  per_block={'none':-(2*8+8*8+9),'identity':-9,'diagonal':-6,'off_diagonal':-3,'full':0}
  for mode in MODES:
   base,model=self.layers(mode);self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in base.parameters()),per_block[mode]*2)
   torch.manual_seed(17);base.blocks[0].modality.train()(x,mask,None);rng=torch.get_rng_state()
   torch.manual_seed(17);model.blocks[0].modality.train()(x,mask,None);self.assertTrue(torch.equal(rng,torch.get_rng_state()),mode)
 def test_diagonal_and_identity_have_no_cross_source_gradient(self):
  for mode in ['none','identity','diagonal']:
   _,model=self.layers(mode);m=model.blocks[0].modality.eval();x=torch.randn(1,4,3,8,requires_grad=True);mask=torch.ones(1,4,3,dtype=torch.bool)
   y,_=m(x,mask,None);y[:,:,0].square().sum().backward();self.assertTrue(torch.equal(x.grad[:,:,1:],torch.zeros_like(x.grad[:,:,1:])))
 def test_constrained_coefficients_update_and_missing_masks(self):
  for mode,n in [('diagonal',3),('off_diagonal',6)]:
   _,model=self.layers(mode);m=model.blocks[0].modality;x=torch.randn(2,5,3,8,requires_grad=True);mask=torch.ones(2,5,3,dtype=torch.bool);mask[0,1,2]=False
   old=m.mixer.weight.detach().clone();opt=torch.optim.AdamW(m.parameters(),lr=.01);m(x,mask,None)[0].square().sum().backward();self.assertEqual(m.mixer.weight.numel(),n);self.assertGreater(m.mixer.weight.grad.abs().sum().item(),0);opt.step();self.assertFalse(torch.equal(old,m.mixer.weight))
   m.eval();changed=x.detach().clone();changed[~mask]=100*torch.randn_like(changed[~mask]);torch.testing.assert_close(m(changed,mask,None)[0],m(x.detach(),mask,None)[0])
 def test_all_missing_and_fixed_identity_remain_finite(self):
  for mode in MODES:
   _,model=self.layers(mode);m=model.blocks[0].modality;x=torch.randn(2,4,3,8,requires_grad=True);mask=torch.zeros(2,4,3,dtype=torch.bool)
   y,r=m(x,mask,None);self.assertTrue(torch.equal(y,torch.zeros_like(y)));self.assertTrue(torch.equal(r,torch.zeros_like(r)));y.sum().backward();self.assertTrue(torch.isfinite(x.grad).all())
 def test_real_dimensions_parameter_counts(self):
  for ds,reference in [('iemocap',2608258),('meld',2278271)]:
   for mode,delta in [('none',-132114),('identity',-18),('diagonal',-12),('off_diagonal',-6),('full',0)]:
    model=DialogueMMMixer(dataclasses.replace(self.cfg(mode),dataset=ds,dim=256,heads=8));self.assertEqual(sum(p.numel() for p in model.parameters()),reference+delta)

if __name__=='__main__':unittest.main()
