"""Clean controls retain signed mixing semantics and every planned seed."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/dialogue_css_clean_matrix_20261210'
def load(name):
    path=HERE/f'{name}.py'
    if not path.exists():raise AssertionError(f'{name} missing')
    spec=importlib.util.spec_from_file_location('clean_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
class CleanQueueTests(unittest.TestCase):
    def setUp(self):
        self.q=load('run_grid');self.plan=json.loads((HERE/'plan.json').read_text())
    def config(self,j):
        c=json.loads((ROOT/'results/dialogue_css_staged_capacity_20261209/runs'/f"{j['dataset']}_dim_0/config.json").read_text())
        extra=dict(**j['policy'],**j['structure'],modality_mixing=j['modality_mixing'],dynamic_modality=j['dynamic_modality'],causal=j['causal'],auxiliary_entropy=False,temporal_modalities='tav')
        c['model'].update(extra);c['training'].update(extra,seed=j['seed'])
        c['effective_auxiliary_policy']=j['policy'];c['effective_structure_policy']=j['structure'];c['effective_modality_mixing']=j['modality_mixing']
        return c
    def test_thirty_independent_jobs_match_clean_matrix_and_merge(self):
        jobs=self.q.make_jobs(self.plan);self.assertEqual(len(jobs),30);self.assertEqual(len({j['id'] for j in jobs}),30)
        self.assertEqual({j['seed'] for j in jobs},{0,1,42})
        expected={'C0':(False,'static',True),'C1':(True,'static',True),'C2':(True,'none',True),'C3':(True,'tiny',True),'C4':(True,'static',False)}
        for j in jobs:
            self.assertEqual((j['structure']['temporal_upgrade'],j['modality_mixing'],j['causal']),expected[j['variant']])
            cmd=self.q.build_command(self.plan,j,'/tmp/new');option=lambda flag:cmd[cmd.index(flag)+1]
            self.assertIn('--no-auxiliary-entropy',cmd);self.assertIn('--no-auxiliary-supervision',cmd)
            self.assertIn('--causal' if j['causal'] else '--no-causal',cmd)
            self.assertEqual(option('--modality-mixing'),j['modality_mixing']);self.assertEqual(option('--router-entropy'),'none');self.assertEqual(option('--fusion-entropy'),'none')
            self.assertEqual(option('--seed'),str(j['seed']));self.assertEqual(option('--selection'),'test');self.assertEqual(option('--batch-size'),'32');self.assertEqual(option('--dropout'),'0.5')
            for flag in ('--dev-ids','--train-ids','--test-ids'):self.assertNotIn(flag,cmd)
            if j['dataset']=='meld':self.assertEqual((j['train_dialogues'],j['train_utterances']),(1152,11098))
    def test_result_validation_rejects_changed_context_aux_or_split(self):
        for j in self.q.make_jobs(self.plan):
            cfg=self.config(j);proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True)
            self.q.validate_result(self.plan,j,proof,cfg)
            for field,value in [('causal',not j['causal']),('class_weight',True),('auxiliary_entropy',True),('selection','dev'),('seed',2025)]:
                wrong=copy.deepcopy(cfg);wrong['training'][field]=value
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            wrong=copy.deepcopy(cfg);wrong['train_dialogue_ids']=wrong['train_dialogue_ids'][:-1]
            with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            wrong=copy.deepcopy(cfg);wrong['effective_modality_mixing']='dynamic'
            with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
    def test_healthy_gpu_admission_blocks_busy_full_or_bad_cards(self):
        self.assertNotIn(4,self.q.HEALTHY)
        devices={i:dict(uuid=u,free_mib=20000,utilization=0,pids=set()) for i,u in self.q.HEALTHY.items()}
        devices[0]['pids']={'11'};self.assertEqual(self.q.select_gpu(self.plan,devices,{0:{'11'}}),0)
        devices[0]['utilization']=100;self.assertNotEqual(self.q.select_gpu(self.plan,devices,{0:{'11'}}),0)
        for d in devices.values():d['free_mib']=7000
        self.assertIsNone(self.q.select_gpu(self.plan,devices,{}))
    def test_pairwise_statistics_keep_reverse_seed_and_missing_triplet(self):
        c=load('collect_results');rows=[]
        for d in ('iemocap','meld'):
            for v in ('C0','C1','C2','C3','C4'):
                for seed in (0,1,42):
                    score=.7 if v=='C1' else .69
                    if d=='meld' and v=='C3' and seed==42:score=.72
                    rows.append(dict(dataset=d,variant=v,seed=seed,state='completed',weighted_f1=score,accuracy=score))
        groups,pairs=c.summarize(rows,[0,1,42]);p=next(p for p in pairs if p['dataset']=='meld' and p['comparison']=='C3-C1')
        self.assertEqual((p['positive_seeds'],p['negative_seeds']),(1,2));self.assertFalse(p['all_positive']);self.assertAlmostEqual(p['weighted_f1']['mean_pp'],0.)
        rows.pop();groups,_=c.summarize(rows,[0,1,42]);g=next(g for g in groups if g['dataset']=='meld' and g['variant']=='C4');self.assertFalse(g['complete']);self.assertIsNone(g['weighted_f1']['sd'])
    def test_failed_runs_remain_visible_and_no_three_seed_claim(self):
        c=load('collect_results');jobs=self.q.make_jobs(self.plan)
        for j in jobs:j.update(state='failed',failure='synthetic failure')
        state=dict(state='failed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        summary=c.collect_payload(self.plan,state,{})
        self.assertEqual(len(summary['runs']),30);self.assertTrue(all(not g['complete'] for g in summary['groups']))
        report=c.render_report(summary);self.assertIn('failed',report);self.assertIn('非因果',report)
    def test_complete_collection_checks_all_six_tiny_parameter_differences(self):
        c=load('collect_results');jobs=self.q.make_jobs(self.plan);artifacts={}
        for j in jobs:
            base=ROOT/'results/dialogue_css_staged_capacity_20261209/runs'/f"{j['dataset']}_dim_0"
            cfg=self.config(j);cfg['source_commit']='a'*40
            cfg['parameter_count']=10000+(1234 if j['variant']=='C3' else 0)
            history=json.loads((base/'history.json').read_text());best=json.loads((base/'best_test_metrics.json').read_text())
            proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True,selected=best)
            artifacts[j['id']]={'config.json':cfg,'history.json':history,'best_test_metrics.json':best,'verification.json':proof};j['state']='completed'
        state=dict(state='completed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        summary=c.collect_payload(self.plan,state,artifacts)
        self.assertEqual(len(summary['runs']),30);self.assertEqual(len(summary['tiny_parameter_checks']),6)
        self.assertTrue(all(x['added_parameters']==1234 for x in summary['tiny_parameter_checks']))
        self.assertTrue(all(g['complete'] for g in summary['groups']))
        wrong=copy.deepcopy(artifacts);name=next(j['id'] for j in jobs if j['variant']=='C3');wrong[name]['config.json']['parameter_count']+=1
        with self.assertRaises(AssertionError):c.collect_payload(self.plan,state,wrong)
if __name__=='__main__':unittest.main()
