import copy,importlib.util,json,unittest
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'experiments/dialogue_css_m_axis_controls_20261211'
s=importlib.util.spec_from_file_location('maq',D/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
class MAxisQueueTests(unittest.TestCase):
 def test_thirty_jobs_all_five_modes(self):
  p=json.loads((D/'plan.json').read_text());jobs=q.make_jobs(p);self.assertEqual(len(jobs),30);self.assertEqual(len({j['id'] for j in jobs}),30);self.assertEqual(sum(j['epochs'] for j in jobs),2250);self.assertNotIn(4,q.HEALTHY)
  for j in jobs:
   cmd=q.build_command(p,j,'unused');self.assertEqual(cmd[cmd.index('--m-axis-variant')+1],j['m_axis_variant']);self.assertEqual(cmd[cmd.index('--synergy-mode')+1],'none');self.assertIn('--no-class-weight',cmd)
   self.assertEqual(j['lr'],.0005 if j['dataset']=='iemocap' else .0000625);self.assertEqual(j['modality_dropout'],.1 if j['dataset']=='iemocap' else 0.)
 def test_existing_full_model_config_and_rejections(self):
  p=json.loads((D/'plan.json').read_text());j=next(j for j in q.make_jobs(p) if j['dataset']=='meld' and j['seed']==0 and j['variant']=='M4');old=P/'results/dialogue_css_meld_lr_refine2_20261211/runs/meld_LR0p0000625_seed0'
  c=json.loads((old/'config.json').read_text());v=json.loads((old/'verification.json').read_text());c['model']['m_axis_variant']=c['training']['m_axis_variant']=c['effective_m_axis_variant']='full';p['source_commit']=c['source_commit'];q.validate_result(p,j,v,c)
  bad=copy.deepcopy(c);bad['model']['m_axis_variant']='diagonal'
  with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)
  bad=copy.deepcopy(c);bad['parameter_count']-=6
  with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)
 def test_parameter_deltas_and_reference_recipes(self):
  p=json.loads((D/'plan.json').read_text());refs=json.loads((D/'m4_reference.json').read_text());self.assertEqual(len(refs),6)
  for r in refs:
   self.assertEqual(r['lr'],p['recipes'][r['dataset']]['lr']);self.assertEqual(r['seed'] in [0,1,42],True)
  self.assertEqual({j['variant']:q.parameter_delta(j) for j in q.make_jobs(p)},dict(M0=-132114,M1=-18,M2=-12,M3=-6,M4=0))
if __name__=='__main__':unittest.main()
