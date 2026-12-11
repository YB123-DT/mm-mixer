import copy,importlib.util,json,unittest
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'experiments/dialogue_css_input_speaker_20261211'
s=importlib.util.spec_from_file_location('inputq',D/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
class InputQueueTests(unittest.TestCase):
 def test_six_fixed_jobs(self):
  p=json.loads((D/'plan.json').read_text());jobs=q.make_jobs(p)
  self.assertEqual(len(jobs),6);self.assertEqual(sum(j['epochs'] for j in jobs),450);self.assertNotIn(4,q.HEALTHY)
  for j in jobs:
   cmd=q.build_command(p,j,'unused');self.assertIn('--no-gated-static-m',cmd);self.assertNotIn('--gated-static-m',cmd)
   self.assertEqual(cmd[cmd.index('--input-dropout')+1],'0.2');self.assertEqual(cmd[cmd.index('--batch-size')+1],'32');self.assertEqual(q.expected_delta(j),0)
   self.assertIn('--no-class-weight',cmd);self.assertIn('--no-auxiliary-supervision',cmd);self.assertIn('--no-speaker-transition',cmd)
 def test_result_protocol(self):
  p=json.loads((D/'plan.json').read_text());j=q.make_jobs(p)[0];old=P/'results/dialogue_css_mechanisms_20261210/runs/iemocap_N3_seed0'
  c=json.loads((old/'config.json').read_text());v=json.loads((old/'verification.json').read_text())
  c['model']['gated_static_m']=c['training']['gated_static_m']=c['effective_gated_static_m']=False
  c['model']['input_dropout']=c['training']['input_dropout']=c['effective_input_dropout']=.2
  c['training']['av_classifier_weight_decay']=None;c['effective_mechanism_policy']['av_classifier_weight_decay']=None
  q.validate_result(p,j,v,c)
  bad=copy.deepcopy(c);bad['model']['input_dropout']=0
  with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)
 def test_collector_single_variant(self):
  s=importlib.util.spec_from_file_location('inputc',D/'collect_results.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)
  self.assertEqual(c.VARIANTS,('F1_linear','InputD20'));self.assertEqual(c.COMPARISONS,(('InputD20','F1_linear'),))
if __name__=='__main__':unittest.main()
