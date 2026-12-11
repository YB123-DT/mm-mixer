import importlib.util,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/dialogue_synib_negative_followup_20261211'))
sys.path.insert(0,str(ROOT/'experiments/dialogue_shortcut_probes_20261211'))
class CenteringTests(unittest.TestCase):
 def test_group_means_missing_singleton_and_gradients(self):
  import torch
  from centered_audio import center_audio,CenteredAudio
  torch.set_num_threads(1);audio=torch.tensor([[1.,3.],[3.,5.],[0.,0.],[2.,4.]])
  result,present,counts=center_audio(audio,torch.tensor([0,0,0,1]));torch.testing.assert_close(result,torch.tensor([[-1.,-1.],[1.,1.],[0.,0.],[0.,0.]]));self.assertEqual(present.tolist(),[True,True,False,True]);self.assertEqual(counts,{0:2,1:1})
  model=CenteredAudio('iemocap','a',dim=8,heads=2,dropout=0.,attention_dropout=0.)
  batch=dict(a=torch.zeros(1,4,1582),umask=torch.ones(1,4,dtype=torch.bool),qmask=torch.nn.functional.one_hot(torch.tensor([[0,0,0,1]]),2).float(),physical_available=torch.tensor([[[1,1,1],[1,1,1],[1,0,1],[1,1,1]]],dtype=torch.bool))
  out=model(batch);self.assertEqual(out['available'].tolist(),[[True,True,False,True]]);self.assertEqual(out['hidden'][0,2].count_nonzero(),0)
  out['logits'].square().mean().backward();self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
if __name__=='__main__':unittest.main()
