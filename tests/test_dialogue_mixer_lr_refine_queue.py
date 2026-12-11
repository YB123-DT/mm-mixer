import copy,importlib.util,json,unittest
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'experiments/dialogue_css_meld_lr_refine_20261211'
s=importlib.util.spec_from_file_location('lrq',D/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
class LRRefineTests(unittest.TestCase):
 def test_fixed_single_variable_twelve_runs(self):
  p=json.loads((D/'plan.json').read_text());jobs=q.make_jobs(p);self.assertEqual(len(jobs),12);self.assertEqual(len({j['id'] for j in jobs}),12);self.assertEqual(sum(j['epochs'] for j in jobs),600);self.assertNotIn(4,q.HEALTHY)
  cmds=[]
  for j in jobs:
   self.assertEqual(j['dataset'],'meld');self.assertEqual(j['dropout'],.4);self.assertEqual(j['modality_dropout'],0.);self.assertEqual(j['synergy_mode'],'none');self.assertFalse(j['class_weight'])
   cmd=q.build_command(p,j,'out');self.assertEqual(cmd[cmd.index('--lr')+1],str(j['lr']));self.assertIn('--no-class-weight',cmd);self.assertEqual(cmd[cmd.index('--synergy-mode')+1],'none');self.assertEqual(cmd[cmd.index('--input-dropout')+1],'0')
   for flag in ['--lr','--seed']:cmd[cmd.index(flag)+1]='VARIABLE'
   cmds.append(cmd)
  self.assertTrue(all(c==cmds[0] for c in cmds));self.assertNotIn(.0001,p['learning_rates'])
 def test_reference_configuration_accepted_and_drift_rejected(self):
  p=json.loads((D/'plan.json').read_text());j=q.make_jobs(p)[0];old=P/'results/dialogue_css_regularization_synergy_20261211/runs/meld_D40_LR1_seed0';c=json.loads((old/'config.json').read_text());v=json.loads((old/'verification.json').read_text());c['training']['lr']=j['lr'];q.validate_result(p,j,v,c)
  bad=copy.deepcopy(c);bad['model']['dropout']=.5
  with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)
  bad=copy.deepcopy(c);bad['model']['synergy_mode']='relay_no_l'
  with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)
  bad=copy.deepcopy(c);bad['training']['class_weight']=True
  with self.assertRaises(AssertionError):q.validate_result(p,j,v,bad)

if __name__=='__main__':unittest.main()
