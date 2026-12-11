"""Protect the prescribed 18-run matrix and reject non-order confounds."""
import copy,importlib.util,json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class OrderQueueTests(unittest.TestCase):
 def setUp(self):
  spec=importlib.util.spec_from_file_location('block_order_queue_test',ROOT/'experiments/dialogue_css_block_order_20261211/run_grid.py');self.q=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.q);self.p=json.loads((ROOT/'experiments/dialogue_css_block_order_20261211/plan.json').read_text())
 def test_only_three_new_orders_and_all_seeds(self):
  jobs=self.q.make_jobs(self.p);self.assertEqual(len(jobs),18);self.assertEqual(sum(j['epochs'] for j in jobs),1350)
  self.assertEqual({(j['dataset'],j['variant'],j['seed']) for j in jobs},{(d,o,s) for d in ['iemocap','meld'] for o in ['O1','O2','O3'] for s in [0,1,42]})
  self.assertTrue(all(j['m_axis_variant']=='full' and self.q.parameter_delta(j)==0 for j in jobs))
 def test_command_keeps_recipe_and_records_order(self):
  for j in self.q.make_jobs(self.p):
   command=self.q.build_command(self.p,j,Path('/tmp')/j['id']);self.assertEqual(command[command.index('--block-order')+1],j['variant']);self.assertEqual(command[command.index('--m-axis-variant')+1],'full');self.assertIn('--causal',command);self.assertIn('--no-class-weight',command);self.assertEqual(command[command.index('--lr')+1],str(j['lr']))
 def test_validator_accepts_order_only_and_rejects_causal_change(self):
  j=next(j for j in self.q.make_jobs(self.p) if j['dataset']=='iemocap' and j['variant']=='O1' and j['seed']==0)
  folder=ROOT/'results/dialogue_css_m_axis_controls_20261211/runs/iemocap_M4_seed0';c=json.loads((folder/'config.json').read_text());v=json.loads((folder/'verification.json').read_text());c['model']['block_order']='O1';c['training']['block_order']='O1';c['source_commit']=self.p['source_commit'];self.q.validate_result(self.p,j,v,c)
  bad=copy.deepcopy(c);bad['model']['causal']=False
  with self.assertRaises(AssertionError):self.q.validate_result(self.p,j,v,bad)
if __name__=='__main__':unittest.main()
