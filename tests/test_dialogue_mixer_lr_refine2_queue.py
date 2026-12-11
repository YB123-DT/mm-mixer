import importlib.util,json,unittest
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'experiments/dialogue_css_meld_lr_refine2_20261211'
s=importlib.util.spec_from_file_location('lrq2',D/'run_grid.py');q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
class LRRefine2Tests(unittest.TestCase):
 def test_nine_fractional_rates_fixed_recipe(self):
  p=json.loads((D/'plan.json').read_text());j=q.make_jobs(p);self.assertEqual(len(j),9);self.assertEqual(len({r['id'] for r in j}),9);self.assertEqual(sum(r['epochs'] for r in j),450);self.assertNotIn(4,q.HEALTHY)
  self.assertEqual(sorted({r['lr'] for r in j}),[.000025,.0000625,.0000875]);self.assertEqual(len({r['variant'] for r in j}),3)
  for r in j:
   c=q.build_command(p,r,'unused');self.assertEqual(c[c.index('--dropout')+1],'0.4');self.assertEqual(c[c.index('--modality-dropout')+1],'0.0');self.assertIn('--no-class-weight',c);self.assertEqual(c[c.index('--synergy-mode')+1],'none')
   self.assertEqual(float(c[c.index('--lr')+1]),r['lr'])
 def test_all_references_and_three_seed_selection(self):
  spec=importlib.util.spec_from_file_location('lr2collector',D/'collect_results.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
  p=json.loads((D/'plan.json').read_text());prior=json.loads((P/p['reference_summary']).read_text());refs=prior['runs']+prior['reference_runs'];self.assertEqual(len(refs),21)
  summary=c.summarize([],refs);self.assertEqual(summary['selected']['lr'],.000075);self.assertEqual(len(summary['groups']),7);self.assertTrue(summary['complete'])
  partial=[dict(refs[0],id='partial',lr=.0000625)]
  summary=c.summarize(partial,refs);self.assertFalse(summary['complete']);self.assertIsNone(summary['selected'])
if __name__=='__main__':unittest.main()
