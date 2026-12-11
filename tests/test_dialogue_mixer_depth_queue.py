import copy,importlib.util,json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class DepthQueueTests(unittest.TestCase):
 def setUp(self):
  spec=importlib.util.spec_from_file_location('depth_queue_test',ROOT/'experiments/dialogue_css_depth_20261211/run_grid.py');self.q=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.q);self.p=json.loads((ROOT/'experiments/dialogue_css_depth_20261211/plan.json').read_text())
 def test_matrix_counts_and_added_parameters(self):
  jobs=self.q.make_jobs(self.p);self.assertEqual(len(jobs),24);self.assertEqual(sum(j['epochs'] for j in jobs),1800)
  self.assertEqual({(j['dataset'],j['layers'],j['block_order'],j['seed']) for j in jobs},{(ds,d,o,s) for ds in ['iemocap','meld'] for d in [3,4] for o in ['O0','O2'] for s in [0,1,42]})
  for j in jobs:self.assertEqual(self.q.parameter_delta(j),(j['layers']-2)*921146)
 def test_command_overrides_depth_without_changing_lr(self):
  for j in self.q.make_jobs(self.p):
   c=self.q.build_command(self.p,j,Path('/tmp')/j['id']);self.assertEqual(c.count('--layers'),1);self.assertEqual(c[c.index('--layers')+1],str(j['layers']));self.assertEqual(c[c.index('--block-order')+1],j['block_order']);self.assertEqual(c[c.index('--lr')+1],str(j['lr']))
 def test_validator_matches_depth_and_rejects_mismatched_layers(self):
  j=next(j for j in self.q.make_jobs(self.p) if j['dataset']=='iemocap' and j['layers']==3 and j['block_order']=='O0' and j['seed']==0);folder=ROOT/'results/dialogue_css_m_axis_controls_20261211/runs/iemocap_M4_seed0';c=json.loads((folder/'config.json').read_text());v=json.loads((folder/'verification.json').read_text());c['model'].update(layers=3,block_order='O0');c['training'].update(layers=3,block_order='O0');c['source_commit']=self.p['source_commit'];c['parameter_count']+=921146;self.q.validate_result(self.p,j,v,c)
  bad=copy.deepcopy(c);bad['training']['layers']=2
  with self.assertRaises(AssertionError):self.q.validate_result(self.p,j,v,bad)
if __name__=='__main__':unittest.main()
