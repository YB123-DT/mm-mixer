"""Staged audio normalization, mild class weighting and modality FFN controls."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/dialogue_css_power_ffn_20261210'

def load(name):
    p=HERE/f'{name}.py'
    if not p.exists():raise AssertionError(f'{name} implementation missing')
    spec=importlib.util.spec_from_file_location('power_ffn_'+name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class PowerFFNQueueTests(unittest.TestCase):
    def setUp(self):
        self.q=load('run_grid');self.plan=json.loads((HERE/'plan.json').read_text())
        self.manifest=json.loads((ROOT/'results/dialogue_css_extended_axes_20261210/normalization/manifest.json').read_text())
    def jobs(self):return self.q.make_jobs(self.plan,self.manifest)
    def config(self,j):
        c=json.loads((ROOT/'results/dialogue_css_extended_axes_20261210/runs'/f"{j['dataset']}_F1_linear_seed{j['seed']}/config.json").read_text())
        c['model'].update(ffn_sharing=j['ffn_sharing'],temporal_sharing=j['temporal_sharing'])
        c['training'].update(ffn_sharing=j['ffn_sharing'],temporal_sharing=j['temporal_sharing'],class_weight=j['class_weight'],class_weight_power=j['class_weight_power'],normalization_stats=j['normalization_stats'],normalization_modalities=j['normalization_modalities'])
        c['effective_ffn_sharing']=j['ffn_sharing'];c['effective_temporal_sharing']=j['temporal_sharing'];c['class_weight_power']=j['class_weight_power']
        c['class_weight_policy']='train_power_mean_one' if j['class_weight'] else 'none'
        c['class_weights']=self.q.expected_class_weights(j['train_class_counts'],j['class_weight_power']) if j['class_weight'] else None
        c['class_weight_ratio']=None if c['class_weights'] is None else max(c['class_weights'])/min(c['class_weights'])
        c['parameter_count']=j['reference_parameter_count']+(self.plan['ffn_parameter_delta'] if j['ffn_sharing']=='modality' else 0)+(self.plan['full_temporal_parameter_delta'] if j['temporal_sharing']=='full' else 0)
        c['normalization']=None
        if j['normalization_modalities']:
            original=json.loads((ROOT/'results/dialogue_css_extended_axes_20261210/runs'/f"{j['dataset']}_Z1_seed{j['seed']}/config.json").read_text())['normalization']
            c['normalization']=dict(original,path=j['normalization_stats'])
        return c
    def test_thirty_jobs_and_exact_independent_controls(self):
        jobs=self.jobs();self.assertEqual(len(jobs),30);self.assertEqual(len({j['id'] for j in jobs}),30)
        self.assertEqual([sum(j['stage']==s for j in jobs) for s in (0,1,2)],[6,12,12]);self.assertEqual({j['seed'] for j in jobs},{0,1,42})
        expected={'ZA':('a',None,'shared','shared'),'W015':('a',.15,'shared','shared'),'W025':('a',.25,'shared','shared'),'T3a':('',None,'modality','shared'),'T3b':('',None,'modality','full')}
        for j in jobs:
            self.assertEqual((j['normalization_modalities'],j['class_weight_power'],j['ffn_sharing'],j['temporal_sharing']),expected[j['variant']])
            cmd=self.q.build_command(self.plan,j,'/tmp/fresh');option=lambda flag:cmd[cmd.index(flag)+1]
            self.assertEqual(option('--fusion-mode'),'concat');self.assertEqual(option('--classifier-head'),'linear')
            self.assertEqual(option('--ffn-sharing'),j['ffn_sharing']);self.assertEqual(option('--temporal-sharing'),j['temporal_sharing'])
            self.assertIn('--no-auxiliary-entropy',cmd);self.assertIn('--no-auxiliary-supervision',cmd);self.assertIn('--causal',cmd)
            if j['class_weight']:
                self.assertIn('--class-weight',cmd);self.assertEqual(float(option('--class-weight-power')),j['class_weight_power'])
            else:self.assertIn('--no-class-weight',cmd);self.assertNotIn('--class-weight-power',cmd)
            if j['variant'].startswith('T3'):self.assertNotIn('--normalization-stats',cmd)
            if j['dataset']=='meld':self.assertEqual((j['train_dialogues'],j['train_utterances']),(1152,11098));self.assertEqual(j['normalization_fit_utterances'],9989)
    def test_phases_depend_on_completion_and_keep_negative_results(self):
        jobs=self.jobs();self.assertEqual(len(self.q.ready_jobs(jobs)),6)
        for j in jobs:
            if j['stage']==0:j.update(state='completed',delta=-9.)
        self.assertEqual(len(self.q.ready_jobs(jobs)),12)
        for j in jobs:
            if j['stage']==1:j['state']='completed'
        self.assertEqual(len(self.q.ready_jobs(jobs)),12)
        next(j for j in jobs if j['stage']==1)['state']='failed';self.assertEqual(self.q.block_dependent_jobs(jobs),12)
    def test_result_validation_checks_power_weights_and_no_confounded_normalization(self):
        for j in self.jobs():
            c=self.config(j);proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True,normalization_verified=bool(j['normalization_modalities']),class_weight_verified=True)
            self.q.validate_result(self.plan,j,proof,c)
            for field,value in [('ffn_sharing','wrong'),('class_weight',not j['class_weight']),('class_weight_power',.5),('seed',2025),('normalization_modalities','tav')]:
                wrong=copy.deepcopy(c);wrong['training'][field]=value
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            if j['class_weight']:
                wrong=copy.deepcopy(c);wrong['class_weights'][0]*=2
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            elif j['variant'].startswith('T3'):
                wrong=copy.deepcopy(c);wrong['normalization']={'sha256':'a'*64}
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
    def test_reused_statistics_provenance_is_separate_from_new_model_source(self):
        self.q.validate_normalization_manifest(self.plan,self.manifest,check_files=False)
        self.assertNotEqual(self.manifest['source_commit'],'a'*40)
        self.assertEqual(self.plan['normalization_source_commit'],self.manifest['source_commit'])
        wrong=copy.deepcopy(self.manifest);wrong['datasets']['meld']['fit_dialogues']=1152
        with self.assertRaises(AssertionError):self.q.validate_normalization_manifest(self.plan,wrong,check_files=False)
    def test_reference_is_f1linear_and_pairs_use_za_for_weights(self):
        c=load('collect_results');refs=c.load_reference(self.plan)
        self.assertEqual(len(refs),6);self.assertTrue(all(r['variant']=='F1_linear' for r in refs))
        rows=[]
        for j in self.jobs():rows.append(dict(dataset=j['dataset'],variant=j['variant'],seed=j['seed'],state='completed',weighted_f1=.7 if j['variant']=='ZA' else .69,accuracy=.7,class_f1=[.5]*len(j['classes']),classes=j['classes']))
        groups,pairs,classes=c.summarize(rows,refs,[0,1,42])
        self.assertEqual({p['comparison'] for p in pairs},{'ZA-F1_linear','W015-ZA','W025-ZA','T3a-F1_linear','T3b-T3a'})
        p=next(p for p in pairs if p['dataset']=='meld' and p['comparison']=='W015-ZA');self.assertEqual(p['negative_seeds'],3)
        rows.pop();groups,_,_=c.summarize(rows,refs,[0,1,42]);g=next(g for g in groups if g['dataset']=='meld' and g['variant']=='T3b');self.assertFalse(g['complete']);self.assertIsNone(g['weighted_f1']['sd'])
    def test_failures_and_blocked_runs_do_not_become_three_seed_claims(self):
        c=load('collect_results');jobs=self.jobs()
        for j in jobs:j.update(state='failed' if j['stage']==0 else 'blocked',failure='test failure')
        state=dict(state='failed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        result=c.collect_payload(self.plan,state,{})
        self.assertEqual(len(result['runs']),30);self.assertEqual(len(result['reference_runs']),6)
        self.assertIn('blocked',c.render_report(result));self.assertIn('fear',c.render_report(result))

if __name__=='__main__':unittest.main()
