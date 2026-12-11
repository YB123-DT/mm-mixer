import importlib.util,itertools,unittest
from pathlib import Path
P=Path(__file__).resolve().parents[1]/'experiments/dialogue_synib_phase1_20261211/analysis.py'
class SynIBPhase1Tests(unittest.TestCase):
 def module(self):
  s=importlib.util.spec_from_file_location('synib_phase1_analysis',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
 def test_all_boolean_coalitions_have_one_exhaustive_category(self):
  m=self.module();eligible={k:True for k in m.COMBINATIONS}
  for bits in itertools.product([False,True],repeat=7):
   pred={k:0 if v else 1 for k,v in zip(m.COMBINATIONS,bits)};r=m.categorize(pred,0,eligible)
   self.assertIn(r['category'],m.CATEGORIES)
   if r['correct']['TAV']:self.assertIn(r['category'],m.CATEGORIES[:4])
   elif any(r['correct'][k] for k in m.SUBSETS):self.assertEqual(r['category'],'negative_transfer')
   else:self.assertEqual(r['category'],'unresolved')
 def test_true_joint_candidates_exclude_single_modality_success(self):
  m=self.module();eligible={k:True for k in m.COMBINATIONS}
  cases=[({'TAV','T'},'text_sufficient'),({'TAV','A','TA'},'av_single_sufficient'),({'TAV','TA'},'bimodal_candidate'),({'TAV'},'strict_trimodal_candidate'),({'T'},'negative_transfer'),({'TA'},'negative_transfer'),(set(),'unresolved')]
  for yes,expected in cases:
   pred={k:0 if k in yes else 1 for k in m.COMBINATIONS};self.assertEqual(m.categorize(pred,0,eligible)['category'],expected)
 def test_no_signal_bias_correct_does_not_become_evidence(self):
  m=self.module();pred={k:1 for k in m.COMBINATIONS};pred['V']=0;eligible={k:True for k in m.COMBINATIONS};eligible['V']=False
  r=m.categorize(pred,0,eligible);self.assertTrue(r['raw_correct']['V']);self.assertFalse(r['correct']['V']);self.assertEqual(r['category'],'unresolved')
  pred['TAV']=0;self.assertEqual(m.categorize(pred,0,eligible)['category'],'strict_trimodal_candidate')
 def test_text_negative_is_subset_of_general_negative(self):
  m=self.module();e={k:True for k in m.COMBINATIONS}
  a=m.categorize({k:0 if k=='T' else 1 for k in m.COMBINATIONS},0,e);self.assertTrue(a['text_negative']);self.assertEqual(a['category'],'negative_transfer')
  b=m.categorize({k:0 if k=='AV' else 1 for k in m.COMBINATIONS},0,e);self.assertFalse(b['text_negative']);self.assertEqual(b['category'],'negative_transfer')
 def test_summarize_preserves_denominators_and_physical_strata(self):
  m=self.module();e={k:True for k in m.COMBINATIONS};samples=[]
  for i,yes in enumerate([{'TAV','T'},{'TAV','TA'},{'T'},{'TAV'}]):
   r=m.categorize({k:0 if k in yes else 1 for k in m.COMBINATIONS},0,e)
   samples.append(dict(dialogue_id='d'+str(i//2),utterance_index=i%2,label=0,physical=dict(T=True,A=True,V=i<2),**r))
  r=m.summarize_samples(samples,['neutral']);self.assertEqual(r['n'],4);self.assertEqual(sum(r['categories'].values()),4);self.assertEqual(r['text_negative'],1);self.assertEqual(r['tav_correct'],3);self.assertEqual(r['joint_candidates'],2)
  self.assertEqual(r['by_physical']['TAV']['n'],2);self.assertEqual(r['by_physical']['TA']['n'],2)
if __name__=='__main__':unittest.main()
