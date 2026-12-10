"""Fixed-checkpoint input removal preserves labels and reveals PR, not only F1."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'experiments/dialogue_css_exit_adapter_20261210/input_diagnostics.py'


def load_module():
    if not SCRIPT.exists():
        raise AssertionError('fixed-checkpoint input diagnostics implementation is missing')
    spec = importlib.util.spec_from_file_location('exit_input_diagnostics', SCRIPT)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class InputDiagnosticsTests(unittest.TestCase):
    def test_six_checkpoints_cover_exactly_twenty_four_fixed_input_conditions(self):
        m = load_module(); jobs = m.make_jobs()
        self.assertEqual(len(jobs), 6)
        self.assertEqual({j['variant'] for j in jobs}, {'F1_linear', 'T3a'})
        self.assertEqual({j['seed'] for j in jobs}, {0, 1, 42})
        self.assertEqual(m.INPUTS, ('tav', 'ta', 'tv', 't'))
        self.assertEqual(len(jobs)*len(m.INPUTS), 24)
        self.assertTrue(all('T3b' not in j['run'] for j in jobs))

    def test_removal_zeros_whole_dialogue_and_masks_without_mutating_source(self):
        m = load_module()
        batch = {k:torch.arange(24.).reshape(2,3,4)+1 for k in 'tav'}
        batch['physical_available'] = torch.ones(2,3,3,dtype=torch.bool)
        batch['umask'] = torch.tensor([[True,True,True],[True,False,False]])
        for keep in m.INPUTS:
            actual = m.remove_modalities(batch, keep)
            for i,k in enumerate('tav'):
                torch.testing.assert_close(actual[k], batch[k] if k in keep else torch.zeros_like(batch[k]))
                self.assertEqual(actual['physical_available'][...,i].any().item(), k in keep)
            self.assertTrue(batch['physical_available'].all())
            self.assertTrue((batch['a']>0).all())
        with self.assertRaises(ValueError):m.remove_modalities(batch,'atv')

    def test_precision_recall_support_prediction_counts_and_confusion(self):
        m = load_module(); names=['neutral','other','disgust']
        labels=[0,0,1,1,2,2];pred=[0,1,1,2,2,2]
        result=m.classification_metrics(labels,pred,names)
        self.assertEqual(result['confusion_matrix'],[[1,1,0],[0,1,1],[0,0,2]])
        self.assertEqual(result['predicted_counts'],[1,2,3])
        d=result['per_class'][2]
        self.assertEqual(d['name'],'disgust');self.assertEqual(d['support'],2)
        self.assertEqual(d['predicted_count'],3)
        self.assertAlmostEqual(d['precision'],2/3);self.assertEqual(d['recall'],1.)
        self.assertAlmostEqual(d['f1'],.8)
        self.assertAlmostEqual(result['accuracy'],4/6)

    def test_tav_replay_requires_predictions_and_all_reported_metrics(self):
        m=load_module();labels=[0,0,1,1,2,2];pred=[0,1,1,2,2,2]
        actual=m.classification_metrics(labels,pred,['neutral','other','disgust'])
        expected={k:actual[k] for k in ('weighted_f1','accuracy','macro_f1')}
        expected['class_f1']=[r['f1'] for r in actual['per_class']]
        recorded=dict(labels=labels,predictions=pred)
        proof=m.verify_tav_replay(actual,labels,pred,expected,recorded)
        self.assertTrue(proof['predictions_exact']);self.assertTrue(proof['metrics_exact'])
        broken=copy.deepcopy(recorded);broken['predictions'][0]=1
        with self.assertRaises(m.ReplayMismatch):m.verify_tav_replay(actual,labels,pred,expected,broken)
        broken=dict(expected);broken['class_f1']=list(expected['class_f1']);broken['class_f1'][2]+=.000001
        with self.assertRaises(m.ReplayMismatch):m.verify_tav_replay(actual,labels,pred,broken,recorded)

    def test_summary_preserves_negative_pairs_sample_sd_and_disgust_recall(self):
        m=load_module();payloads=[];names=['neutral','other','disgust']
        for variant in ('F1_linear','T3a'):
            for seed in (0,1,42):
                metric=m.classification_metrics([0,0,1,1,2,2],[0,1,1,2,2,2],names)
                records={}
                for keep in m.INPUTS:
                    v=copy.deepcopy(metric)
                    v['weighted_f1']+=({0:.02,1:-.03,42:.01}[seed] if variant=='T3a' else 0)
                    records[keep]=dict(metrics=v,labels=[0,0,1,1,2,2],predictions=[0,1,1,2,2,2])
                payloads.append(dict(job=dict(variant=variant,seed=seed,id=f'{variant}_{seed}'),
                                     classes=names,results=records))
        report=m.summarize(payloads)
        self.assertEqual(len(report['runs']),24)
        pair=next(p for p in report['variant_comparisons'] if p['input']=='tav')
        self.assertEqual(pair['positive_seeds'],2);self.assertEqual(pair['negative_seeds'],1)
        self.assertAlmostEqual(pair['weighted_f1_pp']['mean'],0.)
        self.assertGreater(pair['weighted_f1_pp']['sd'],2.)
        self.assertIn('disgust_recall_pp',pair['per_seed'][0])
        group=next(g for g in report['groups'] if g['variant']=='T3a' and g['input']=='tav')
        self.assertEqual(group['n'],3);self.assertEqual(group['per_class'][2]['recall']['mean'],1.)

    def test_t3b_25_36_is_a_mean_not_an_individual_seed(self):
        m=load_module()
        values=[.25225225225225223,.3225806451612903,.18604651162790695]
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'summary.json'
            path.write_text(json.dumps({'runs':[dict(dataset='meld',variant='T3b',seed=s,state='completed',
                  classes=['neutral','surprise','fear','sadness','joy','disgust','anger'],
                  class_f1=[0,0,0,0,0,v,0]) for s,v in zip((0,1,42),values)]}))
            audit=m.audit_t3b(path)
            self.assertTrue(audit['mean_matches_25_36_to_2dp'])
            self.assertFalse(audit['any_seed_matches_25_36_to_2dp'])
            self.assertAlmostEqual(audit['mean_disgust_f1_pct'],25.362647,places=5)


if __name__=='__main__':unittest.main()
