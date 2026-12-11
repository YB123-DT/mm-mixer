import importlib.util,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class NegativeStabilityTests(unittest.TestCase):
 def module(self):
  spec=importlib.util.spec_from_file_location('negative_stability',ROOT/'experiments/dialogue_synib_negative_followup_20261211/stability.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
 def test_general_stability_does_not_imply_one_stable_subset(self):
  m=self.module();rows=[]
  for subset in ['TA','TV','AV']:
   correct={k:k==subset for k in m.SUBSETS};correct['TAV']=False;rows.append(correct)
  r=m.case_stability(rows);self.assertTrue(r['general_3of3']);self.assertEqual(r['stable_subsets'],[]);self.assertEqual(r['stable_buckets'],[])
 def test_buckets_overlap_and_text_has_own_name(self):
  m=self.module();c={k:k in ['TA','TV','T'] for k in (*m.SUBSETS,'TAV')};r=m.case_stability([c,c,c])
  self.assertEqual(set(r['stable_buckets']),{'V_added_to_TA','A_added_to_TV','AV_added_to_T'});self.assertTrue(r['general_3of3'])
 def test_one_seed_flip_is_not_three_seed_stability(self):
  m=self.module();c={k:k=='TA' for k in (*m.SUBSETS,'TAV')};d=dict(c,TAV=True);r=m.case_stability([c,c,d]);self.assertFalse(r['general_3of3']);self.assertEqual(r['stable_buckets'],[])
class UnimodalReferenceTests(unittest.TestCase):
 def model_module(self):
  spec=importlib.util.spec_from_file_location('unimodal_reference',ROOT/'experiments/dialogue_synib_negative_followup_20261211/unimodal.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
 def test_one_stream_causal_missing_masks_and_independence(self):
  import torch
  m=self.model_module();torch.set_num_threads(1)
  for modality,width in [('t',1024),('a',1582),('v',342)]:
   torch.manual_seed(7);model=m.UnimodalCausal('iemocap',modality,dim=8,heads=2,dropout=0.,attention_dropout=0.).eval()
   self.assertEqual(model.classifier.in_features,8)
   self.assertTrue(all(b.temporal.raw_decay.shape==(1,2,2) for b in model.blocks))
   self.assertFalse(any('modality.' in n or 'projections.' in n for n,_ in model.named_parameters()))
   x=torch.randn(1,6,width);x[:,1]=0;batch={modality:x,'umask':torch.ones(1,6,dtype=torch.bool),'qmask':torch.nn.functional.one_hot(torch.tensor([[0,1,0,1,1,0]]),2).float()}
   out=model(batch);changed={k:v.clone() for k,v in batch.items()};changed[modality][:,4:]+=10*torch.randn_like(changed[modality][:,4:])
   torch.testing.assert_close(out['logits'][:,:4],model(changed)['logits'][:,:4],atol=0,rtol=0)
   self.assertEqual(out['hidden'][:,1].count_nonzero(),0);self.assertFalse(out['available'][0,1])
   self.assertEqual(out['available'].sum().item(),5)
   extra=dict(batch,t=torch.randn(1,6,1024),a=torch.randn(1,6,1582),v=torch.randn(1,6,342));extra[modality]=x
   torch.testing.assert_close(out['logits'],model(extra)['logits'],atol=0,rtol=0)
   model.train();model(batch)['logits'].square().sum().backward()
   self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

class ReferenceArtifactTests(unittest.TestCase):
 def test_csv_transfer_preserves_crlf_bytes(self):
  import base64,tempfile
  spec=importlib.util.spec_from_file_location('reference_collection',ROOT/'experiments/dialogue_synib_negative_followup_20261211/collect_references.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  original=b'dialogue_id,label\r\nd1,2\r\n'
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'samples.csv';m.restore_csv(base64.b64encode(original).decode('ascii'),path);self.assertEqual(path.read_bytes(),original)

if __name__=='__main__':unittest.main()
