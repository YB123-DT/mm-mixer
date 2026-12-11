import dataclasses,sys,unittest
from unittest.mock import patch
import torch
from torch import nn
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
from dialogue_mixer import train

class InputDropoutTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(7)
 def config(self,**kw):
  opts=dict(dim=8,heads=2,dropout=.5,temporal_upgrade=True,fusion_mode='concat',classifier_head='linear',modality_mixing='static',dynamic_modality=False,auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',auxiliary_context='projection')
  opts.update(kw);return MixerConfig('meld',**opts)
 def batch(self):
  c=self.config();valid=torch.tensor([[1,1,1,1],[1,1,0,0]],dtype=torch.bool)
  b={'umask':valid,'qmask':torch.nn.functional.one_hot(torch.tensor([[0,1,0,1],[0,1,0,0]]),9).float()}
  for m,w in c.input_dims.items():b[m]=torch.randn(2,4,w)*valid[...,None]
  b['v'][0,1]=0;return b
 def test_cli_and_validation(self):
  for value in [-.1,1.,float('nan'),True]:
   with self.assertRaises(ValueError):self.config(input_dropout=value)
  argv=['mm','train','--dataset','meld','--pickle','unused','--output','unused','--input-dropout','.2']
  with patch.object(sys,'argv',argv),patch.object(train,'run_training') as run:train.main()
  args,c=run.call_args.args;self.assertEqual(c.input_dropout,.2);self.assertEqual(args.input_dropout,.2)
 def test_zero_default_rng_and_weights_unchanged(self):
  torch.manual_seed(9);a=DialogueMMMixer(self.config());rng=torch.get_rng_state()
  torch.manual_seed(9);b=DialogueMMMixer(self.config(input_dropout=0.));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  self.assertEqual(list(a.state_dict()),list(b.state_dict()))
  batch=self.batch()
  for training in [False,True]:
   a.train(training);b.train(training)
   torch.manual_seed(19);x=a(batch);rng=torch.get_rng_state()
   torch.manual_seed(19);y=b(batch);self.assertTrue(torch.equal(x['logits'],y['logits']));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
 def test_dropout_before_layernorm_and_eval_equivalence(self):
  torch.manual_seed(9);a=DialogueMMMixer(self.config(input_dropout=0.))
  torch.manual_seed(9);b=DialogueMMMixer(self.config(input_dropout=.2));batch=self.batch()
  self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
  a.eval();b.eval();self.assertTrue(torch.equal(a(batch)['logits'],b(batch)['logits']))
  captured={};handles=[]
  for m in ['t','a','v']:
   def capture(mod,args,m=m):captured[m]=args[0].detach().clone()
   handles.append(b.projections[m][0].register_forward_pre_hook(capture))
  original={m:batch[m].clone() for m in ['t','a','v']};b.train();out=b(batch)
  for h in handles:h.remove()
  for m in ['t','a','v']:
   self.assertTrue(torch.equal(batch[m],original[m]))
   expected=batch[m]/.8
   self.assertTrue(torch.all((captured[m]==0)|torch.isclose(captured[m],expected)))
   active=batch[m]!=0;rate=(captured[m][active]==0).float().mean().item();self.assertGreater(rate,.15);self.assertLess(rate,.25)
  self.assertTrue(torch.isfinite(out['logits']).all())
 def test_physical_mask_precedes_augmentation_and_missing_stays_zero(self):
  class ZeroInput(nn.Module):
   def forward(self,x):return x*0
  model=DialogueMMMixer(self.config(input_dropout=.2));model.input_feature_dropout=ZeroInput();model.train();batch=self.batch();out=model(batch)
  expected=torch.stack([(batch[m].norm(dim=-1)>1e-6)&batch['umask'] for m in ['t','a','v']],-1)
  self.assertTrue(torch.equal(out['physical_available'],expected))
  self.assertTrue(torch.equal(out['hidden'][~out['dropped_available']],torch.zeros_like(out['hidden'][~out['dropped_available']])))
  out['logits'][batch['umask']].square().sum().backward();self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
 def test_training_backward_and_eval_causality(self):
  model=DialogueMMMixer(self.config(input_dropout=.2));b=self.batch();model.train();out=model(b)
  out['logits'][b['umask']].square().sum().backward();self.assertGreater(model.projections['t'][1].weight.grad.abs().sum().item(),0)
  model.eval();old=model(b)['logits'];other={k:x.clone() for k,x in b.items()}
  for m in ['t','a','v']:other[m][:,2:]=torch.randn_like(other[m][:,2:])
  torch.testing.assert_close(model(other)['logits'][:,:2],old[:,:2],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
