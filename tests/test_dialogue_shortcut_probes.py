import importlib.util,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/dialogue_synib_negative_followup_20261211'))
sys.path.insert(0,str(ROOT/'experiments/dialogue_shortcut_probes_20261211'))
class CenteringTests(unittest.TestCase):
 def test_group_means_missing_singleton_and_gradients(self):
  import torch
  from centered_audio import center_audio,CenteredAudio
  torch.set_num_threads(1);audio=torch.tensor([[1.,3.],[3.,5.],[0.,0.],[2.,4.]])
  result,present,counts=center_audio(audio,torch.tensor([0,0,0,1]));torch.testing.assert_close(result,torch.tensor([[-1.,-1.],[1.,1.],[0.,0.],[0.,0.]]));self.assertEqual(present.tolist(),[True,True,False,True]);self.assertEqual(counts,{0:2,1:1})
  model=CenteredAudio('iemocap','a',dim=8,heads=2,dropout=0.,attention_dropout=0.)
  batch=dict(a=torch.zeros(1,4,1582),umask=torch.ones(1,4,dtype=torch.bool),qmask=torch.nn.functional.one_hot(torch.tensor([[0,0,0,1]]),2).float(),physical_available=torch.tensor([[[1,1,1],[1,1,1],[1,0,1],[1,1,1]]],dtype=torch.bool))
  out=model(batch);self.assertEqual(out['available'].tolist(),[[True,True,False,True]]);self.assertEqual(out['hidden'][0,2].count_nonzero(),0)
  out['logits'].square().mean().backward();self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
class ProbeStatisticsTests(unittest.TestCase):
 def module(self):
  spec=importlib.util.spec_from_file_location('probe_statistics',ROOT/'experiments/dialogue_shortcut_probes_20261211/analyze_probes.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
 def test_error_categories_do_not_force_unknowns_into_far(self):
  m=self.module();self.assertEqual(m.category('anger','frustration'),'operational_near_pair');self.assertEqual(m.category('anger','neutral'),'nonneutral_to_neutral');self.assertEqual(m.category('anger','excited'),'opposite_valence');self.assertEqual(m.category('surprise','joy'),'other_unassigned');self.assertEqual(m.category('neutral','joy'),'other_unassigned')
 def test_ece_hand_computed_and_top2(self):
  m=self.module();r=m.ece([[.9,.1],[.2,.8]],[0,0]);self.assertAlmostEqual(r['accuracy'],.5);self.assertAlmostEqual(r['ece'],.45)
  r=m.error_audit([dict(prediction=0,label=1,probabilities=[.8,.15,.05])],['neutral','anger','joy']);self.assertEqual(r['overconfident_errors']['true_top2_n'],1)
 def test_noise_grouping_and_confidence_matching(self):
  m=self.module();rows=[]
  for sigma in [.05,.1,.2]:
   for dia in ['a','b']:
    for correct in [True,False]:rows.append(dict(available=True,confidence=.9,sigma=sigma,correct=correct,dialogue_id=dia,flip_rate=0. if correct else 1.,original_top_probability_drop=.1,true_probability_drop=.1))
  out=m.noise_summary(rows)
  for r in out:self.assertEqual(r['flip_delta_wrong_minus_correct'],1.);self.assertEqual(r['matched_confidence_flip_delta_wrong_minus_correct'],1.);self.assertEqual(r['dialogue_bootstrap95'],[1.,1.])
if __name__=='__main__':unittest.main()
