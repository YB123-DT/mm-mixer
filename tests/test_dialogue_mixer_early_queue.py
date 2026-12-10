"""Early-private FFN queue and complete 2x2 historical comparison contracts."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/dialogue_css_early_calibration_20261210'
def load(name):
    path=HERE/f'{name}.py'
    if not path.exists():raise AssertionError(f'{name} missing')
    spec=importlib.util.spec_from_file_location('early_'+name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class EarlyQueueTests(unittest.TestCase):
    def setUp(self):self.q=load('run_grid');self.plan=json.loads((HERE/'plan.json').read_text())
    def config(self,j):
        c=json.loads((ROOT/'results/dialogue_css_extended_axes_20261210/runs'/f"{j['dataset']}_F1_linear_seed{j['seed']}/config.json").read_text())
        c['model']['ffn_sharing']='early';c['training'].update(ffn_sharing='early',class_weight_power=None)
        c.update(effective_ffn_sharing='early',class_weight_power=None,class_weight_ratio=None,parameter_count=j['reference_parameter_count']+1052160)
        return c
    def test_six_fresh_raw_jobs_and_450_epochs(self):
        jobs=self.q.make_jobs(self.plan);self.assertEqual(len(jobs),6);self.assertEqual(sum(j['epochs'] for j in jobs),450)
        self.assertEqual(len(self.q.ready_jobs(jobs)),6);self.assertEqual({j['seed'] for j in jobs},{0,1,42})
        for j in jobs:
            self.assertEqual((j['variant'],j['ffn_sharing']),('E','early'))
            cmd=self.q.build_command(self.plan,j,'/tmp/fresh')
            self.assertEqual(cmd[cmd.index('--ffn-sharing')+1],'early');self.assertIn('--no-class-weight',cmd)
            self.assertNotIn('--normalization-stats',cmd);self.assertNotIn('--dev-ids',cmd)
        self.assertNotIn('normalization_manifest',self.plan)
    def test_strict_mode_parameter_and_replay_validation(self):
        for j in self.q.make_jobs(self.plan):
            c=self.config(j);proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True,class_weight_verified=True)
            self.q.validate_result(self.plan,j,proof,c)
            for field,value in [('ffn_sharing','exit'),('class_weight',True),('temporal_sharing','full'),('normalization_modalities','a'),('seed',2025)]:
                wrong=copy.deepcopy(c);wrong['training'][field]=value
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            wrong=copy.deepcopy(c);wrong['parameter_count']+=1
            with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,dict(proof,class_weight_verified=False),c)
    def test_healthy_card_resource_guards(self):
        self.assertNotIn(4,self.q.HEALTHY)
        cards={i:dict(uuid=u,free_mib=7000,utilization=0,pids=set()) for i,u in self.q.HEALTHY.items()}
        self.assertIsNone(self.q.select_gpu(self.plan,cards,{}))
        cards[0].update(free_mib=20000,utilization=100,pids={'99'});self.assertIsNone(self.q.select_gpu(self.plan,cards,{}))
    def test_three_pinned_references_and_pairing(self):
        c=load('collect_results');refs=c.load_reference(self.plan);self.assertEqual(len(refs),18)
        self.assertEqual({r['variant'] for r in refs},{'F1_linear','T3a','S1'})
        wrong=copy.deepcopy(self.plan);wrong['reference_summaries'][1]['sha256']='0'*64
        with self.assertRaises(AssertionError):c.load_reference(wrong)
        rows=[dict(dataset=j['dataset'],variant='E',seed=j['seed'],state='completed',weighted_f1=.69 if j['seed']!=42 else .75,accuracy=.7,macro_f1=.5,class_f1=[.4]*len(j['classes']),classes=j['classes']) for j in self.q.make_jobs(self.plan)]
        groups,pairs,stats=c.summarize(rows,refs,[0,1,42])
        self.assertEqual({p['comparison'] for p in pairs},{'E-F1_linear','E-S1','T3a-E','T3a-S1'})
        interactions=c.factorial_effects(rows,refs,[0,1,42]);self.assertTrue(all(p['complete'] for p in interactions))
        for p in interactions:
            for e in p['per_seed']:
                idx={(r['dataset'],r['variant'],r['seed']):r for r in rows+refs};d=p['dataset'];s=e['seed']
                expected=100*(idx[d,'T3a',s]['weighted_f1']-idx[d,'E',s]['weighted_f1']-idx[d,'S1',s]['weighted_f1']+idx[d,'F1_linear',s]['weighted_f1'])
                self.assertAlmostEqual(e['weighted_f1_pp'],expected)
        rows.pop();groups,_,_=c.summarize(rows,refs,[0,1,42]);self.assertFalse(next(g for g in groups if g['dataset']=='meld' and g['variant']=='E')['complete'])
    def test_failures_preserved_without_invented_statistics(self):
        c=load('collect_results');jobs=self.q.make_jobs(self.plan)
        for j in jobs:j.update(state='failed',failure='fixture')
        state=dict(state='failed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        s=c.collect_payload(self.plan,state,{})
        self.assertEqual((len(s['runs']),len(s['reference_runs'])),(6,18));self.assertIn('failed',c.render_report(s))
        self.assertTrue(all(not p['complete'] for p in s['factorial_interactions']))
    def test_completed_collection_matches_parameters_and_full_metrics(self):
        c=load('collect_results');jobs=self.q.make_jobs(self.plan);artifacts={}
        for j in jobs:
            base=ROOT/'results/dialogue_css_extended_axes_20261210/runs'/f"{j['dataset']}_F1_linear_seed{j['seed']}"
            cfg=self.config(j);cfg['source_commit']='a'*40
            h=json.loads((base/'history.json').read_text());best=json.loads((base/'best_test_metrics.json').read_text())
            proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True,class_weight_verified=True,selected=best)
            artifacts[j['id']]={'config.json':cfg,'history.json':h,'best_test_metrics.json':best,'verification.json':proof};j['state']='completed'
        s=c.collect_payload(self.plan,dict(state='completed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs}),artifacts)
        self.assertEqual(len(s['parameter_checks']),6);self.assertTrue(all(g['complete'] for g in s['groups']))
        report=c.render_report(s);self.assertIn('Macro',report);self.assertIn('T3a−E−S1+F1_linear',report)
if __name__=='__main__':unittest.main()
