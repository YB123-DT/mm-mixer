import copy,importlib.util,json,unittest
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).resolve().parents[1];D=P/'experiments/dialogue_css_regularization_synergy_20261211'
s=importlib.util.spec_from_file_location('rsqueue',D/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
class StagedQueueTests(unittest.TestCase):
 def setUp(self):self.p=json.loads((D/'plan.json').read_text());self.refs=[r for r in json.loads((P/'results/dialogue_css_extended_axes_20261210/summary.json').read_text())['runs'] if r['variant']=='F1_linear']
 def complete(self,jobs,stage,score=.64):
  for j in jobs:
   if j['stage']<=stage:j.update(state='completed',result={'selected':dict(weighted_f1=score+j['seed']*1e-7,accuracy=score+.005)})
 def test_counts_budget_commands(self):
  jobs=q.make_jobs(self.p);self.assertEqual(len(jobs),63);self.assertEqual(len({j['id'] for j in jobs}),63);self.assertEqual(sum(j['epochs'] for j in jobs),4050)
  self.assertEqual([sum(j['stage']==n for j in jobs) for n in range(4)],[6,27,18,12]);self.assertNotIn(4,q.HEALTHY)
  for j in jobs:
   if j['stage']>1:continue
   c=q.build_command(self.p,j,'unused');self.assertIn('--no-class-weight',c);self.assertIn('--no-gated-static-m',c);self.assertEqual(c[c.index('--input-dropout')+1],'0');self.assertEqual(c[c.index('--synergy-mode')+1],'none')
   self.assertEqual(c.count('--dropout'),1);self.assertEqual(c.count('--modality-dropout'),1);self.assertEqual(q.delta_parameters(j),0)
 def test_base_selection_all_three_and_historical_fallback(self):
  jobs=q.make_jobs(self.p);self.complete(jobs,1,.61);s=q.select_bases(self.p,jobs,self.refs)
  self.assertTrue(all(s['selected'][ds]['variant']=='F1_linear' for ds in ['iemocap','meld']))
  target=[j for j in jobs if j['variant']=='D30_LR2']
  for j in target:j['result']['selected']['weighted_f1']=.68
  # A single extremely high seed does not override its low three-seed mean.
  other=[j for j in jobs if j['variant']=='D20_LR1']
  for j in other:j['result']['selected']['weighted_f1']=.6
  other[0]['result']['selected']['weighted_f1']=.8
  s=q.select_bases(self.p,jobs,self.refs);self.assertEqual(s['selected']['meld']['variant'],'D30_LR2');self.assertEqual(s['selected']['meld']['recipe'],dict(dropout=.3,lr=.0002,modality_dropout=0.))
  target[0]['state']='failed'
  with self.assertRaises(AssertionError):q.select_bases(self.p,jobs,self.refs)
 def test_sequential_dependencies_and_resolution(self):
  jobs=q.make_jobs(self.p);state={'jobs':{j['id']:j for j in jobs}}
  self.assertTrue(all(j['stage']==0 for j in q.resource.ready_jobs(jobs)))
  self.complete(jobs,0);self.assertTrue(all(j['stage']==1 for j in q.resource.ready_jobs(jobs)))
  self.assertFalse(q.resolve(self.p,state,self.refs));self.complete(jobs,1);self.assertTrue(q.resolve(self.p,state,self.refs))
  for j in jobs:
   if j['stage']>=2:self.assertEqual(j['lr'],self.p['base_recipes'][j['dataset']]['lr'])
  self.assertTrue(all(j['stage']==2 for j in q.resource.ready_jobs(jobs)))
  self.complete(jobs,2,.7);self.assertTrue(q.resolve(self.p,state,self.refs));mode=state['synergy_selection']['selected']['mode']
  for j in jobs:
   if j['stage']==3:
    self.assertEqual(j['synergy_mode'],mode);self.assertTrue(j['class_weight']);c=q.build_command(self.p,j,'unused');self.assertIn('--class-weight-power',c);self.assertNotIn('--no-class-weight',c);self.assertNotIn('--normalization-stats',c)
 def test_one_shared_S_mode_not_best_seed_or_dataset(self):
  jobs=q.make_jobs(self.p);self.complete(jobs,1,.6);bases=q.select_bases(self.p,jobs,self.refs);self.complete(jobs,2,.67)
  for j in jobs:
   if j['stage']==2:j['result']['selected']['weighted_f1']=.69 if j['synergy_mode']=='relay_l' else .67
  s=q.select_synergy(self.p,jobs,bases);self.assertEqual(s['selected']['mode'],'relay_l')
 def test_no_disguised_baseline_configuration_drift(self):
  job=q.make_jobs(self.p)[0];old=P/'results/dialogue_css_mechanisms_20261210/runs/iemocap_N3_seed0';c=json.loads((old/'config.json').read_text());v=json.loads((old/'verification.json').read_text())
  c['model']['gated_static_m']=c['training']['gated_static_m']=c['effective_gated_static_m']=False
  c['model']['input_dropout']=c['training']['input_dropout']=c['effective_input_dropout']=0.
  c['model']['synergy_mode']=c['training']['synergy_mode']=c['effective_synergy_mode']='none'
  c['model']['modality_dropout']=c['training']['modality_dropout']=0.
  c['training']['av_classifier_weight_decay']=None;c['effective_mechanism_policy']['av_classifier_weight_decay']=None
  q.validate_result(self.p,job,v,c)
  bad=copy.deepcopy(c);bad['training']['lr']*=2
  with self.assertRaises(AssertionError):q.validate_result(self.p,job,v,bad)
  bad=copy.deepcopy(c);bad['model']['input_dropout']=.2
  with self.assertRaises(AssertionError):q.validate_result(self.p,job,v,bad)

if __name__=='__main__':unittest.main()
