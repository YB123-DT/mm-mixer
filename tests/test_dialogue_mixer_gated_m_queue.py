import copy
import importlib.util
import json
from pathlib import Path
import unittest
P=Path(__file__).resolve().parents[1];E=P/'experiments/dialogue_css_gated_m_20261211'
s=importlib.util.spec_from_file_location('gated_queue',E/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
class GatedQueueTests(unittest.TestCase):
 def test_six_independent_fixed_jobs(self):
  p=json.loads((E/'plan.json').read_text());jobs=q.make_jobs(p)
  self.assertEqual(len(jobs),6);self.assertEqual(len({j['id'] for j in jobs}),6);self.assertEqual(sum(j['epochs'] for j in jobs),450)
  self.assertNotIn(4,q.HEALTHY)
  for j in jobs:
   cmd=q.build_command(p,j,'unused');self.assertIn('--gated-static-m',cmd)
   self.assertIn('--no-auxiliary-supervision',cmd);self.assertIn('--no-auxiliary-entropy',cmd);self.assertIn('--no-class-weight',cmd)
   self.assertIn('--no-speaker-transition',cmd);self.assertNotIn('--av-classifier-weight-decay',cmd)
   self.assertEqual(cmd[cmd.index('--temporal-mechanism')+1],'none');self.assertEqual(cmd[cmd.index('--rdrop-alpha')+1],'0.0')
   self.assertEqual(cmd[cmd.index('--batch-size')+1],'32');self.assertEqual(q.expected_delta(j),18)
 def test_result_protocol_validation_and_rejection(self):
  p=json.loads((E/'plan.json').read_text());j=q.make_jobs(p)[0]
  old=P/'results/dialogue_css_mechanisms_20261210/runs/iemocap_N3_seed0'
  cfg=json.loads((old/'config.json').read_text());v=json.loads((old/'verification.json').read_text())
  cfg['model']['gated_static_m']=cfg['training']['gated_static_m']=cfg['effective_gated_static_m']=True
  cfg['training']['av_classifier_weight_decay']=None;cfg['effective_mechanism_policy']['av_classifier_weight_decay']=None;cfg['parameter_count']+=18
  q.validate_result(p,j,v,cfg)
  for key in ['gated_static_m','speaker_transition']:
   bad=copy.deepcopy(cfg);bad['model'][key]=not bad['model'][key]
   with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)
  bad=copy.deepcopy(cfg);bad['training']['lr']*=2
  with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)
 def test_collector_has_no_unrequested_variants(self):
  spec=importlib.util.spec_from_file_location('gated_collector',E/'collect_results.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
  self.assertEqual(c.VARIANTS,('F1_linear','GatedM'));self.assertEqual(c.COMPARISONS,(('GatedM','F1_linear'),))
  g,ps,cl=c.summarize([],[],[0,1,42]);self.assertEqual(len(g),4);self.assertTrue(all(x['weighted_f1']['mean'] is None for x in g))
if __name__=='__main__':unittest.main()
