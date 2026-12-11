import unittest
import torch
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
class DepthTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def config(self,order,layers):return MixerConfig('iemocap',dim=8,heads=2,layers=layers,dropout=0.,attention_dropout=0.,modality_dropout=0.,temporal_upgrade=True,modality_mixing='static',auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',auxiliary_context='projection',fusion_mode='concat',classifier_head='linear',block_order=order)
 def test_depth_traces_equal_order_capacity_and_added_gradients(self):
  counts=[]
  for depth in [2,3,4]:
   state=None;rng=None
   for order in ['O0','O2']:
    torch.manual_seed(9);net=DialogueMMMixer(self.config(order,depth)).eval()
    if state is None:state={k:v.clone() for k,v in net.state_dict().items()};rng=torch.get_rng_state();counts.append(sum(p.numel() for p in net.parameters()))
    else:
     self.assertEqual(state.keys(),net.state_dict().keys());self.assertTrue(torch.equal(rng,torch.get_rng_state()))
     for k,v in state.items():torch.testing.assert_close(v,net.state_dict()[k],rtol=0,atol=0)
    calls=[];handles=[]
    for b in net.blocks:
     for name,part in [('L',b.temporal),('M',b.modality),('D',b.ffn)]:handles.append(part.register_forward_pre_hook(lambda module,args,name=name:calls.append(name)))
    batch={m:torch.randn(1,5,w) for m,w in net.config.input_dims.items()};batch.update(umask=torch.tensor([[True,True,True,True,False]]),qmask=torch.nn.functional.one_hot(torch.tensor([[0,1,0,1,0]]),2).float());batch['v'][:,1]=0
    out=net(batch);expected='MLD'*depth if order=='O2' else ''.join('LMD' if i%2==0 else 'MLD' for i in range(depth));self.assertEqual(''.join(calls),expected)
    for h in handles:h.remove()
    changed={k:v.clone() for k,v in batch.items()};changed['t'][:,3:]+=20
    torch.testing.assert_close(out['logits'][:,:3],net(changed)['logits'][:,:3],rtol=0,atol=0);self.assertEqual(out['hidden'][0,1,2].count_nonzero(),0)
    net.train();net(batch)['logits'].square().mean().backward()
    for b in net.blocks:
     for p in b.parameters():self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())
     self.assertGreater(b.ffn[0].weight.grad.norm().item(),0.)
   self.assertEqual(sum(p.numel() for p in net.parameters()),counts[-1])
  self.assertGreater(counts[1],counts[0]);self.assertEqual(counts[2]-counts[1],counts[1]-counts[0])
if __name__=='__main__':unittest.main()
