import dataclasses,importlib.util,json,unittest
from pathlib import Path
import torch
from dialogue_mixer.model import MixerConfig,DialogueMMMixer
ROOT=Path(__file__).resolve().parents[1]
class F1BidirectionalTests(unittest.TestCase):
 def test_six_jobs_only_change_causal_with_matching_recipes(self):
  spec=importlib.util.spec_from_file_location('biqueue',ROOT/'experiments/dialogue_css_m_axis_controls_20261211/run_grid.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
  p=json.loads((ROOT/'experiments/dialogue_css_f1_bidirectional_20261211/plan.json').read_text());jobs=q.make_jobs(p)
  self.assertEqual(len(jobs),6);self.assertEqual(sum(j['epochs'] for j in jobs),450);self.assertNotIn(4,q.HEALTHY)
  for j in jobs:
   cmd=q.build_command(p,j,'unused');self.assertIn('--no-causal',cmd);self.assertNotIn('--causal',cmd);self.assertEqual(j['m_axis_variant'],'full');self.assertEqual(q.parameter_delta(j),0)
   self.assertEqual(j['lr'],.0005 if j['dataset']=='iemocap' else .0000625)
 def test_full_f1_model_future_sensitivity_and_initialization(self):
  torch.set_num_threads(1);opts=dict(dim=8,heads=2,temporal_upgrade=True,modality_mixing='static',dynamic_modality=False,auxiliary_context='projection',auxiliary_supervision=False,auxiliary_entropy=False,router_entropy='none',fusion_entropy='none',fusion_mode='concat',classifier_head='linear')
  torch.manual_seed(19);causal=DialogueMMMixer(MixerConfig('iemocap',**opts)).eval();rng=torch.get_rng_state()
  torch.manual_seed(19);bi=DialogueMMMixer(MixerConfig('iemocap',**opts,causal=False)).eval();self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  for k,v in causal.state_dict().items():self.assertTrue(torch.equal(v,bi.state_dict()[k]))
  batch={m:torch.randn(1,6,w) for m,w in causal.config.input_dims.items()};batch['umask']=torch.ones(1,6,dtype=torch.bool);batch['qmask']=torch.nn.functional.one_hot(torch.tensor([[0,1,0,1,1,0]]),2).float()
  altered={k:v.clone() for k,v in batch.items()}
  for m in ['t','a','v']:altered[m][:,4:]+=10*torch.randn_like(altered[m][:,4:])
  with torch.no_grad():
   torch.testing.assert_close(causal(batch)['logits'][:,:4],causal(altered)['logits'][:,:4],atol=0,rtol=0)
   self.assertGreater((bi(batch)['logits'][:,:4]-bi(altered)['logits'][:,:4]).abs().max().item(),1e-5)

if __name__=='__main__':unittest.main()
