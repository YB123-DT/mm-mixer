import importlib.util,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/dialogue_synib_negative_followup_20261211'))
sys.path.insert(0,str(ROOT/'experiments/dialogue_synib_history_20261211'))
class NoLTests(unittest.TestCase):
 def test_retained_initialization_pointwise_masks_and_backward(self):
  import torch
  from unimodal import UnimodalCausal
  from no_l import UnimodalNoL
  torch.set_num_threads(1)
  for modality,width in [('t',1024),('a',1582),('v',342)]:
   kwargs=dict(dataset='iemocap',modality=modality,dim=8,heads=2,dropout=0.,attention_dropout=0.)
   torch.manual_seed(0);base=UnimodalCausal(**kwargs).eval()
   torch.manual_seed(0);local=UnimodalNoL(**kwargs).eval()
   for name,p in local.named_parameters():torch.testing.assert_close(p,dict(base.named_parameters())[name],rtol=0,atol=0)
   self.assertFalse(any('temporal' in n for n,_ in local.named_parameters()))
   batch={modality:torch.randn(1,4,width),'umask':torch.ones(1,4,dtype=torch.bool),'qmask':torch.nn.functional.one_hot(torch.tensor([[0,1,0,1]]),2).float()}
   batch[modality][:,2]=0;old=local(batch)
   changed={k:v.clone() for k,v in batch.items()};changed[modality][:,0]+=100;changed['qmask']=1-changed['qmask']
   torch.testing.assert_close(old['logits'][:,1:],local(changed)['logits'][:,1:],rtol=0,atol=0)
   self.assertFalse(old['available'][0,2]);self.assertEqual(old['hidden'][0,2].count_nonzero(),0)
   local.train();local(batch)['logits'].square().mean().backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in local.parameters()))
class HistoryRankingTests(unittest.TestCase):
 def module(self):
  spec=importlib.util.spec_from_file_location('history_analysis',ROOT/'experiments/dialogue_synib_history_20261211/analyze_history.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
 def test_strict_prefix_and_first_turn(self):
  m=self.module();self.assertEqual(m.previous_indices([0,1,0,1,0],2),[0]);self.assertEqual(m.previous_indices([0,1,0,1,0],0),[])
  self.assertEqual(m.previous_indices([0,1,0,0,1],2),[0])
 def test_missing_history_ties_and_wrong_history_remain_visible(self):
  m=self.module();rows=[dict(label=0,T=dict(prediction=0),A=dict(prediction=1),score=s) for s in [[1.,0.],[0.,1.],[.5,.5],None]]
  r=m.rank_history(rows,lambda x:x['score']);self.assertEqual((r['eligible'],r['history_available'],r['correct_side_preferred'],r['wrong_side_preferred'],r['ties']),(4,3,1,1,1));self.assertEqual(r['win_rate_excluding_ties'],.5)
if __name__=='__main__':unittest.main()
