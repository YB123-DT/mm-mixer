import importlib.util
import json
from pathlib import Path
import unittest
P=Path(__file__).resolve().parents[1]/'experiments/dialogue_css_mechanisms_20261210'
s=importlib.util.spec_from_file_location('mechanism_queue',P/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
class QueueTests(unittest.TestCase):
 def test_grid_and_single_changes(self):
  plan=json.loads((P/'plan.json').read_text());jobs=q.make_jobs(plan)
  self.assertEqual(len(jobs),36);self.assertEqual(len({j['id'] for j in jobs}),36)
  self.assertEqual(sum(j['epochs'] for j in jobs),2700)
  for j in jobs:
   active=sum([j['temporal_mechanism']!='none',j['speaker_transition'],j['av_classifier_weight_decay'] is not None,j['rdrop_alpha']>0])
   self.assertEqual(active,1)
   cmd=q.build_command(plan,j,'/tmp/no-run')
   self.assertIn('--no-class-weight',cmd);self.assertIn('--no-auxiliary-entropy',cmd)
   self.assertIn('--no-auxiliary-supervision',cmd);self.assertNotIn('--temporal-conv',cmd)
   self.assertEqual(cmd[cmd.index('--batch-size')+1],'32')
   self.assertEqual(cmd[cmd.index('--temporal-mechanism')+1],j['temporal_mechanism'])
   self.assertNotIn('--normalization-stats',cmd)
   self.assertIn(q.expected_delta(j),[0,6,72,98,394752])
 def test_bad_gpu_excluded_and_shared_consolidation(self):
  p=json.loads((P/'plan.json').read_text());self.assertNotIn(4,q.HEALTHY)
  devices={i:dict(uuid=u,free_mib=20000,utilization=10,pids=set()) for i,u in q.HEALTHY.items()}
  own={2:{'100'}};devices[2]['pids']={'100'}
  self.assertEqual(q.select_gpu(p,devices,own),2)
 def test_collect_does_not_claim_incomplete_means(self):
  spec=importlib.util.spec_from_file_location('mechanism_collector',P/'collect_results.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
  groups,pairs,classes=c.summarize([],[],[0,1,42])
  self.assertTrue(all(not g['complete'] and g['weighted_f1']['mean'] is None for g in groups))
  self.assertEqual(len(groups),14);self.assertEqual(len(pairs),14)
if __name__=='__main__':unittest.main()
