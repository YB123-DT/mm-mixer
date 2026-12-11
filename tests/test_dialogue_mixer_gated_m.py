import dataclasses
import sys
import unittest
from unittest.mock import patch
import torch
from dialogue_mixer.model import DialogueMMMixer,MixerConfig,StaticModalityMixing
from dialogue_mixer.gated_modality import GatedSignedModalityMixing
from dialogue_mixer import train

class GatedMTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(73)
 def config(self,**kwargs):
  opts=dict(dim=8,heads=2,temporal_upgrade=True,dropout=.5,attention_dropout=.1,modality_dropout=.1,
            fusion_mode='concat',classifier_head='linear',modality_mixing='static',dynamic_modality=False,
            auxiliary_context='projection',auxiliary_entropy=False,auxiliary_supervision=False,
            router_entropy='none',fusion_entropy='none')
  opts.update(kwargs);return MixerConfig('meld',**opts)
 def inputs(self):
  x=torch.randn(2,5,3,8);mask=torch.ones(2,5,3,dtype=torch.bool);mask[0,1,2]=False;mask[1,3:]=False
  return x,mask
 def test_configuration_and_cli(self):
  for opts in [dict(modality_mixing='dynamic'),dict(static_groups=16,dim=256),dict(gated_static_m=1)]:
   with self.assertRaises(ValueError):self.config(**dict({'gated_static_m':True},**opts))
  argv=['mm','train','--dataset','meld','--pickle','unused','--output','unused','--gated-static-m','--modality-mixing','static']
  with patch.object(sys,'argv',argv),patch.object(train,'run_training') as run:train.main()
  args,cfg=run.call_args.args;self.assertTrue(args.gated_static_m);self.assertTrue(cfg.gated_static_m)
 def test_zero_start_forward_rng_and_common_gradients(self):
  for training in [False,True]:
   cfg=self.config();torch.manual_seed(3);base=StaticModalityMixing(cfg);rng=torch.get_rng_state()
   torch.manual_seed(3);gate=GatedSignedModalityMixing(cfg);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
   base.train(training);gate.train(training);x,mask=self.inputs();a=x.clone().requires_grad_();b=x.clone().requires_grad_()
   torch.manual_seed(4);old,old_route=base(a,mask,None);rng=torch.get_rng_state()
   torch.manual_seed(4);new,new_route=gate(b,mask,None)
   self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(torch.equal(old,new));self.assertTrue(torch.equal(old_route,new_route))
   probe=torch.randn_like(old);(old*probe).sum().backward();(new*probe).sum().backward()
   torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0)
   for name,p in base.named_parameters():torch.testing.assert_close(p.grad,dict(gate.named_parameters())[name].grad,atol=0,rtol=0)
   self.assertTrue(torch.isfinite(gate.gate_weight.grad).all());self.assertGreater(gate.gate_weight.grad.abs().sum().item(),0)
 def test_formula_and_missing_source_target(self):
  cfg=self.config(dropout=0.);m=GatedSignedModalityMixing(cfg)
  with torch.no_grad():m.gate_weight.normal_()
  x,mask=self.inputs();y,route=m(x,mask,None);n=m.norm(x)*mask[...,None]
  allowed=mask[...,None]&mask[...,None,:];g=2*torch.sigmoid((m.gate_weight*allowed)@n)
  expected=(x+(route@m.value(n))*g)*mask[...,None]
  torch.testing.assert_close(y,expected,atol=0,rtol=0)
  changed=x.clone();changed[~mask]=torch.randn_like(changed[~mask])*100
  torch.testing.assert_close(m(changed,mask,None)[0],y,atol=0,rtol=0)
  self.assertTrue(torch.equal(route[~allowed],torch.zeros_like(route[~allowed])))
 def test_all_missing_finite_forward_backward(self):
  m=GatedSignedModalityMixing(self.config());x,mask=self.inputs();mask.zero_();x.requires_grad_()
  y,route=m(x,mask,None);self.assertTrue(torch.equal(y,torch.zeros_like(y)));self.assertTrue(torch.equal(route,torch.zeros_like(route)))
  y.sum().backward();self.assertTrue(torch.equal(x.grad,torch.zeros_like(x.grad)))
  self.assertTrue(torch.equal(m.gate_weight.grad,torch.zeros_like(m.gate_weight.grad)))
 def test_no_missing_edge_gradients_and_real_update(self):
  m=GatedSignedModalityMixing(self.config(dropout=0.));x,mask=self.inputs();mask[:,:,2]=False
  opt=torch.optim.AdamW(m.parameters(),lr=.01);opt.zero_grad();m(x,mask,None)[0].square().sum().backward()
  self.assertTrue(torch.equal(m.gate_weight.grad[2],torch.zeros(3)));self.assertTrue(torch.equal(m.gate_weight.grad[:,2],torch.zeros(3)))
  self.assertGreater(m.gate_weight.grad[:2,:2].abs().sum().item(),0);opt.step();self.assertGreater(m.gate_weight.abs().sum().item(),0)
 def test_full_model_initialization_causality_and_parameters(self):
  for ds in ['iemocap','meld']:
   cfg=dataclasses.replace(self.config(dim=256,heads=8),dataset=ds)
   torch.manual_seed(37);base=DialogueMMMixer(cfg);rng=torch.get_rng_state()
   torch.manual_seed(37);gate=DialogueMMMixer(dataclasses.replace(cfg,gated_static_m=True));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
   self.assertEqual(sum(p.numel() for p in gate.parameters())-sum(p.numel() for p in base.parameters()),18)
   valid=torch.tensor([[1,1,1,0]],dtype=torch.bool);batch={'umask':valid,'qmask':torch.nn.functional.one_hot(torch.tensor([[0,1,0,0]]),cfg.speakers).float()}
   for mod,w in cfg.input_dims.items():batch[mod]=torch.randn(1,4,w)*valid[...,None]
   batch['v'][0,1]=0
   for training in [False,True]:
    base.train(training);gate.train(training)
    torch.manual_seed(11);a=base(batch);rng=torch.get_rng_state()
    torch.manual_seed(11);b=gate(batch);self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(torch.equal(a['logits'],b['logits']))
   gate.eval()
   for block in gate.blocks:block.modality.gate_weight.data.normal_()
   old=gate(batch)['logits'];changed={k:v.clone() for k,v in batch.items()}
   for mod in cfg.input_dims:changed[mod][:,2]=torch.randn_like(changed[mod][:,2])*10
   torch.testing.assert_close(old[:,:2],gate(changed)['logits'][:,:2],atol=0,rtol=0)

if __name__=='__main__':unittest.main()
