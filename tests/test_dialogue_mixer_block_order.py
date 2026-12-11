import unittest
import torch
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
class OrderTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def config(self,order='O0',**extra):
  v=dict(dataset='iemocap',dim=8,heads=2,dropout=0.,attention_dropout=0.,modality_dropout=0.,temporal_upgrade=True,modality_mixing='static',auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',auxiliary_context='projection',fusion_mode='concat',classifier_head='linear',block_order=order);v.update(extra);return MixerConfig(**v)
 def inputs(self,c):
  b={m:torch.randn(1,4,w) for m,w in c.input_dims.items()};b.update(umask=torch.tensor([[True,True,True,False]]),qmask=torch.nn.functional.one_hot(torch.tensor([[0,1,0,1]]),2).float());b['v'][:,1]=0;return b
 def test_traces_parameters_initialization_and_causality(self):
  expected={'O0':'LMDMLD','O1':'LMDLMD','O2':'MLDMLD','O3':'MLDLMD'};state=None;rng=None;counts=[]
  for name,trace in expected.items():
   torch.manual_seed(7);model=DialogueMMMixer(self.config(name)).eval();counts.append(sum(p.numel() for p in model.parameters()))
   if state is None:state={k:v.clone() for k,v in model.state_dict().items()};rng=torch.get_rng_state()
   else:
    self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(state.keys(),model.state_dict().keys())
    for k,v in state.items():torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
   calls=[];handles=[]
   for block in model.blocks:
    for tag,part in [('L',block.temporal),('M',block.modality),('D',block.ffn)]:handles.append(part.register_forward_pre_hook(lambda module,args,tag=tag:calls.append(tag)))
   batch=self.inputs(model.config);out=model(batch);self.assertEqual(''.join(calls),trace)
   for h in handles:h.remove()
   changed={k:v.clone() for k,v in batch.items()};changed['t'][:,2:]+=20
   torch.testing.assert_close(out['logits'][:,:2],model(changed)['logits'][:,:2],rtol=0,atol=0);self.assertEqual(out['hidden'][0,1,2].count_nonzero(),0)
   model.train();model(batch)['logits'].square().mean().backward();self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
  self.assertEqual(len(set(counts)),1)
 def test_invalid_order_layers_and_first_l_aux_guard(self):
  with self.assertRaises(ValueError):self.config('bad')
  with self.assertRaises(ValueError):self.config('O1',layers=5)
  with self.assertRaises(ValueError):DialogueMMMixer(self.config('O2',auxiliary_supervision=True,auxiliary_context='first_l'))
if __name__=='__main__':unittest.main()
