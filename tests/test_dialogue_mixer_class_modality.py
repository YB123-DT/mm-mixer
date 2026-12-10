"""Fixed-checkpoint class/modality interventions retain pairing and provenance."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'experiments/dialogue_css_early_calibration_20261210/class_modality.py'


def load_script():
    if not SCRIPT.is_file():
        raise AssertionError('class_modality implementation is missing')
    spec = importlib.util.spec_from_file_location('class_modality', SCRIPT)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class ClassModalityTests(unittest.TestCase):
    def setUp(self):
        self.m = load_script()

    def test_plan_is_84_conditions_with_only_60_fresh_and_24_reused(self):
        jobs=self.m.make_jobs()
        self.assertEqual(len(jobs),12)
        self.assertEqual(len({j['id'] for j in jobs}),12)
        self.assertEqual(sum(len(j['fresh_inputs']) for j in jobs),60)
        self.assertEqual(sum(len(j['reused_inputs']) for j in jobs),24)
        for j in jobs:
            self.assertEqual(set(j['fresh_inputs'])|set(j['reused_inputs']),set(self.m.INPUTS))
            self.assertFalse(set(j['fresh_inputs'])&set(j['reused_inputs']))
            self.assertEqual(j['fresh_inputs'],list(self.m.INPUTS) if j['dataset']=='iemocap' else ['av','a','v'])
            self.assertIn(j['seed'],[0,1,42])
            self.assertEqual(j['variant'] in ('F1_linear','T3a'),True)

    def test_removal_zeros_entire_dialogue_and_raw_physical_flags_without_mutating_source(self):
        batch={m:torch.ones(2,5,8) for m in 'tav'}
        batch['physical_available']=torch.ones(2,5,3,dtype=torch.bool)
        batch['labels']=torch.zeros(2,5,dtype=torch.long)
        for keep in self.m.INPUTS:
            result=self.m.remove_modalities(batch,keep)
            for index,modality in enumerate('tav'):
                self.assertEqual(bool(result[modality].any()),modality in keep)
                self.assertEqual(bool(result['physical_available'][...,index].any()),modality in keep)
        self.assertTrue(batch['physical_available'].all())
        self.assertTrue(all(batch[m].all() for m in 'tav'))
        for keep in ('','at','x','tavx'):
            with self.assertRaises(ValueError):self.m.remove_modalities(batch,keep)

    def test_true_class_corrected_harmed_and_net_counts_use_the_same_utterances(self):
        names=['a','b','c'];labels=[0,0,1,1,2,2]
        before=[1,0,1,2,0,2];after=[0,1,1,1,2,1]
        a=dict(labels=labels,predictions=after,metrics=self.m.classification_metrics(labels,after,names))
        b=dict(labels=labels,predictions=before,metrics=self.m.classification_metrics(labels,before,names))
        effect=self.m.paired_effect(a,b,names,'tav','ta')
        c=effect['per_class'][0]
        self.assertEqual((c['corrected'],c['harmed'],c['net_correct']), (1,1,0))
        self.assertEqual(c['corrected_utterance_indices'],[0]);self.assertEqual(c['harmed_utterance_indices'],[1])
        self.assertEqual(effect['per_class'][1]['net_correct'],1)
        self.assertEqual(effect['per_class'][2]['net_correct'],0)
        self.assertEqual(effect['net_correct'],1)
        self.assertAlmostEqual(effect['accuracy_pp'],100/6)
        self.assertEqual(effect['added_modality'],'v')
        joint=self.m.paired_effect(a,b,names,'tav','t')
        self.assertEqual(joint['kind'],'joint')
        self.assertEqual(joint['added_modality'],'av')
        wrong=copy.deepcopy(b);wrong['labels']=[0]*6
        with self.assertRaises(ValueError):self.m.paired_effect(a,wrong,names,'tav','ta')
        with self.assertRaises(ValueError):self.m.paired_effect(a,b,names,'ta','tv')

    def test_reused_results_are_hash_and_checkpoint_bound(self):
        path=ROOT/'results/dialogue_css_exit_adapter_inputs_20261210/runs/meld_F1_linear_seed0/result.json'
        payload=json.loads(path.read_text());job=next(j for j in self.m.make_jobs() if j['id']=='meld_F1_linear_seed0')
        self.m.validate_reused(payload,job,payload['checkpoint']['sha256'],payload['training']['model'],payload['data']['sha256'])
        for field in ('checkpoint','source','seed','data','proof'):
            bad=copy.deepcopy(payload)
            if field=='checkpoint':bad['checkpoint']['sha256']='0'*64
            elif field=='source':bad['evaluation']['source_sha256']['model.py']='0'*64
            elif field=='seed':bad['job']['seed']=42
            elif field=='data':bad['data']['sha256']='0'*64
            else:bad['tav_replay']['predictions_exact']=False
            with self.subTest(field=field),self.assertRaises(ValueError):
                self.m.validate_reused(bad,job,payload['checkpoint']['sha256'],payload['training']['model'],payload['data']['sha256'])

    def test_summary_has_all_84_rows_and_10_marginal_comparisons_per_checkpoint(self):
        self.assertEqual(len(self.m.COMPARISONS),10)
        payloads=[]
        for job in self.m.make_jobs():
            names=['a','b','c','d','e','f']+(['g'] if job['dataset']=='meld' else [])
            labels=list(range(len(names)))*2
            results={}
            for k,keep in enumerate(self.m.INPUTS):
                pred=list(labels)
                if k%2:pred[0]=1
                results[keep]=dict(labels=labels,predictions=pred,metrics=self.m.classification_metrics(labels,pred,names),
                                   origin='reused' if keep in job['reused_inputs'] else 'fresh')
            payloads.append(dict(job=job,classes=names,results=results))
        summary=self.m.summarize(payloads)
        self.assertEqual(len(summary['runs']),84)
        self.assertEqual(len(summary['groups']),28)
        self.assertEqual(len(summary['marginal_effects']),120)
        self.assertEqual(len(summary['marginal_groups']),40)
        self.assertEqual(summary['conditions'],dict(total=84,fresh=60,reused=24))
        self.assertEqual({g['n'] for g in summary['groups']},{3})
        self.assertTrue(any(p['weighted_f1_pp']<0 for p in summary['marginal_effects']))
        with self.assertRaises(ValueError):self.m.summarize(payloads[:-1])


if __name__=='__main__':unittest.main()
