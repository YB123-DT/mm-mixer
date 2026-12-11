"""Protect conflict denominators, entropy direction and mask eligibility."""
import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).resolve().parents[1]/'experiments/dialogue_synib_negative_followup_20261211/analyze_conflict_confidence.py'
spec=importlib.util.spec_from_file_location('conflict_confidence',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def row(label,t,a,available=True):
 return dict(label=label,label_name=str(label),T=dict(prediction=t,available=True,confidence=.9,normalized_entropy=.2,top1_top2=.8),A=dict(prediction=a,available=available,confidence=.6,normalized_entropy=.7,top1_top2=.3))
class ConflictConfidenceTests(unittest.TestCase):
 def test_conflict_denominator_and_entropy_direction(self):
  # One T-right, one A-right, both-wrong conflict, same prediction, missing A.
  r=m.compare([row(0,0,1),row(1,0,1),row(2,0,1),row(0,0,0),row(0,0,1,False)],'T','A')
  self.assertEqual((r['total'],r['both_available'],r['disagree'],r['exactly_one_correct'],r['both_wrong_disagree']),(5,4,3,2,1))
  for metric in m.METRICS:self.assertEqual(r['metrics'][metric]['win_rate'],.5)
  t=m.compare([row(0,0,1)],'T','A');self.assertEqual(t['metrics']['normalized_entropy']['win_rate'],1.)
  a=m.compare([row(1,0,1)],'T','A');self.assertEqual(a['metrics']['normalized_entropy']['win_rate'],0.)
 def test_empty_and_ties_are_explicit(self):
  self.assertIsNone(m.compare([],'T','A')['metrics']['confidence']['win_rate'])
  r=row(0,0,1)
  for name in m.METRICS:r['A'][name]=r['T'][name]
  result=m.compare([r],'T','A')['metrics']['confidence'];self.assertEqual(result['ties'],1);self.assertEqual(result['selector_correct_on_all_disagreements'],.5)
if __name__=='__main__':unittest.main()
