import math,unittest
import torch
from dialogue_mixer.model import DialogueMMMixer,MixerConfig

class NonlinearUpLRTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def model(self,mode):
  torch.manual_seed(19)
  return DialogueMMMixer(MixerConfig('meld',dim=8,heads=2,modality_mixing='static',m_axis_variant=mode))
 def test_only_output_matrices_receive_multiplier_and_update(self):
  from dialogue_mixer.nonlinear_training import make_optimizer
  for mode in ['gelu_residual','swiglu_residual']:
   m=self.model(mode);opt,policy=make_optimizer(m,lr=.001,weight_decay=0.,up_lr_multiplier=10.)
   selected={id(p) for g in opt.param_groups if g['lr']==.01 for p in g['params']}
   expected={id(b.modality.up.weight) for b in m.blocks};self.assertEqual(selected,expected)
   self.assertEqual(policy['parameter_count'],96);self.assertEqual(len(policy['parameters']),2)
   groups=[id(p) for g in opt.param_groups for p in g['params']];self.assertEqual(len(groups),len(set(groups)));self.assertEqual(set(groups),{id(p) for p in m.parameters()})
   before={n:p.detach().clone() for n,p in m.named_parameters()}
   for p in m.parameters():p.grad=torch.ones_like(p)
   opt.step()
   for n,p in m.named_parameters():
    scale=.01 if id(p) in expected else .001
    torch.testing.assert_close(before[n]-p,torch.full_like(p,scale),rtol=1e-4,atol=1e-7)
 def test_default_matches_original_adamw_and_rejects_invalid(self):
  from dialogue_mixer.nonlinear_training import make_optimizer
  m=self.model('full');opt,policy=make_optimizer(m,lr=.001,weight_decay=.0001,up_lr_multiplier=1.)
  self.assertIsNone(policy);self.assertEqual(len(opt.param_groups),1)
  self.assertEqual(opt.param_groups[0]['lr'],.001)
  for value in [0,-1,float('nan'),float('inf'),True]:
   with self.assertRaises(ValueError):make_optimizer(m,lr=.001,weight_decay=0.,up_lr_multiplier=value)
  with self.assertRaises(ValueError):make_optimizer(m,lr=.001,weight_decay=0.,up_lr_multiplier=10.)
 def test_cosine_preserves_group_ratio_and_checkpoint_reloads(self):
  from dialogue_mixer.nonlinear_training import make_optimizer
  from dialogue_mixer.train import make_lr_scheduler
  m=self.model('swiglu_residual');opt,_=make_optimizer(m,lr=.001,weight_decay=.0001,up_lr_multiplier=10.)
  scheduler=make_lr_scheduler(opt,'cosine',4)
  for epoch in range(4):
   expected=.001*(1+math.cos(math.pi*epoch/4))/2
   self.assertAlmostEqual(opt.param_groups[0]['lr'],expected);self.assertAlmostEqual(opt.param_groups[1]['lr'],10*expected)
   opt.step();scheduler.step()
  state=opt.state_dict();other,_=make_optimizer(self.model('swiglu_residual'),lr=.001,weight_decay=.0001,up_lr_multiplier=10.)
  other.load_state_dict(state);self.assertEqual([g['lr'] for g in other.param_groups],[0.,0.])

if __name__=='__main__':unittest.main()
