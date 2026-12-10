"""Frozen raw-feature logits retain complete utterance alignment without fitting."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'experiments/dialogue_css_early_calibration_20261210/cache_logits.py'


def module():
    if not SCRIPT.exists():raise AssertionError('frozen cache implementation is missing')
    spec=importlib.util.spec_from_file_location('cached_logits',SCRIPT)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


class CachedLogitsTests(unittest.TestCase):
    def test_matrix_is_twelve_checkpoints_two_datasets_models_three_seeds(self):
        m=module();jobs=m.make_jobs()
        self.assertEqual(len(jobs),12)
        self.assertEqual({(j['dataset'],j['model'],j['seed']) for j in jobs},
                         {(d,v,s) for d in ('iemocap','meld') for v in ('F1_linear','T3a') for s in (0,1,42)})
        self.assertTrue(all('/runs/'+j['id'] in j['run'] for j in jobs))
        self.assertIn('BiasLogits',m.REMOTE_ROOT)
        self.assertNotIn('EarlyCalibration',m.REMOTE_ROOT)

    def test_collect_drops_padding_and_retains_original_dialogue_and_position_ids(self):
        m=module()
        class Fixed(torch.nn.Module):
            def forward(self,batch):return {'logits':batch['t']}
        logits=torch.tensor([[[.1,.8,.2],[.9,.3,.2],[9.,9.,9.]],[[.1,.2,.7],[9.,9.,9.],[9.,9.,9.]]])
        batch=dict(t=logits,labels=torch.tensor([[1,0,-100],[2,-100,-100]]),
                   umask=torch.tensor([[1,1,0],[1,0,0]],dtype=torch.bool),dialogue_ids=['d0',17])
        arrays=m.collect_logits(Fixed().eval(),[batch],{'d0':['u0','u1'],17:['u2']})
        np.testing.assert_array_equal(arrays['logits'],np.array([[.1,.8,.2],[.9,.3,.2],[.1,.2,.7]],dtype=np.float32))
        np.testing.assert_array_equal(arrays['labels'],[1,0,2])
        np.testing.assert_array_equal(arrays['dialogue_ids'],['d0','d0','17'])
        np.testing.assert_array_equal(arrays['positions'],[0,1,0])
        np.testing.assert_array_equal(arrays['utterance_ids'],['u0','u1','u2'])
        self.assertEqual(arrays['logits'].dtype,np.dtype('float32'))
        self.assertEqual(arrays['labels'].dtype,np.dtype('int64'))
        with tempfile.TemporaryDirectory() as tmp:
            cache=m.save_cache(Path(tmp)/'train.npz',arrays,'train',3)
            with np.load(cache['path'],allow_pickle=False) as saved:
                self.assertEqual(set(saved.files),set(arrays));np.testing.assert_array_equal(saved['logits'],arrays['logits'])
            self.assertTrue(cache['seen_by_checkpoint']);self.assertFalse(cache['fit_performed'])
            self.assertEqual(cache['class_counts'],[1,1,1]);self.assertEqual(cache['sha256'],m.sha256(cache['path']))

    def test_replay_checks_predictions_labels_and_class_metrics_exactly(self):
        m=module();arr=dict(logits=np.array([[3,1],[0,2],[1,4]],np.float32),labels=np.array([0,1,0],np.int64))
        actual=m.metrics(arr['labels'],arr['logits'].argmax(-1),2)
        expected=dict(actual,epoch=7);recorded=dict(labels=[0,1,0],predictions=[0,1,1])
        self.assertTrue(m.verify_replay(arr,expected,recorded)['predictions_exact'])
        changed=copy.deepcopy(recorded);changed['predictions'][2]=0
        with self.assertRaises(m.ReplayMismatch):m.verify_replay(arr,expected,changed)
        changed=copy.deepcopy(expected);changed['class_f1'][0]+=.000000001
        with self.assertRaises(m.ReplayMismatch):m.verify_replay(arr,changed,recorded)

    def test_training_count_and_split_audit_rejects_overlap_bad_counts_normalization(self):
        m=module()
        cfg=dict(model={'dataset':'meld'},training={'class_weight':False},normalization=None,
                 class_weight_policy='none',train_dialogue_ids=['tr0','tr1'],test_dialogue_ids=['te0'],train_class_counts=[2,1])
        self.assertEqual(m.validate_splits(cfg,['tr0','tr1'],['te0'],[2,1]),True)
        for key,value in [('train_class_counts',[1,2]),('test_dialogue_ids',['tr0']),('normalization',{'path':'x'})]:
            broken=copy.deepcopy(cfg);broken[key]=value
            with self.assertRaises(ValueError):m.validate_splits(broken,['tr0','tr1'],['te0'],[2,1])

    def test_manifest_only_contains_metadata_paths_not_raw_arrays_or_test_fit(self):
        m=module();records=[]
        for j in m.make_jobs():
            records.append(dict(state='completed',job=j,classes=list(range(6 if j['dataset']=='iemocap' else 7)),
                checkpoint={'sha256':'c'},cache={s:dict(path=f'/remote/{j["id"]}/{s}.npz',sha256='n',
                    samples=4,seen_by_checkpoint=s=='train',fit_performed=False) for s in ('train','test')},
                replay={'predictions_exact':True,'labels_exact':True,'metrics_exact':True},metadata_path='/remote/metadata.json'))
        result=m.manifest(records)
        self.assertEqual(len(result['runs']),12);self.assertFalse(result['bias_fitted'])
        self.assertTrue(all(not row['cache']['test']['seen_by_checkpoint'] for row in result['runs']))
        self.assertTrue(all('logits' not in row and 'labels' not in row for row in result['runs']))
        self.assertEqual(result['array_keys']['logits'],'float32[N,C]')
        with self.assertRaises(ValueError):m.manifest(records+records[:1])


if __name__=='__main__':unittest.main()
