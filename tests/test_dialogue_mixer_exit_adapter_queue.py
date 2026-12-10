"""Raw F1-linear exit-FFN/adapter32 protocol and paired result checks."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/dialogue_css_exit_adapter_20261210'
def load(name):
    p=HERE/f'{name}.py'
    if not p.exists():raise AssertionError(f'{name} implementation missing')
    s=importlib.util.spec_from_file_location('exit_adapter_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
class ExitAdapterQueueTests(unittest.TestCase):
    def setUp(self):self.q=load('run_grid');self.plan=json.loads((HERE/'plan.json').read_text())
    def config(self,j):
        c=json.loads((ROOT/'results/dialogue_css_extended_axes_20261210/runs'/f"{j['dataset']}_F1_linear_seed{j['seed']}/config.json").read_text())
        c['model']['ffn_sharing']=j['ffn_sharing'];c['training'].update(ffn_sharing=j['ffn_sharing'],class_weight_power=None)
        c['effective_ffn_sharing']=j['ffn_sharing'];c['class_weight_power']=None;c['class_weight_ratio']=None
        c['parameter_count']=j['reference_parameter_count']+j['parameter_delta'];return c
    def test_twelve_fresh_raw_independent_jobs_exact_recipe(self):
        jobs=self.q.make_jobs(self.plan);self.assertEqual(len(jobs),12);self.assertEqual(len({j['id'] for j in jobs}),12)
        self.assertEqual({j['variant'] for j in jobs},{'S1','S2'});self.assertEqual({j['seed'] for j in jobs},{0,1,42})
        self.assertEqual(len(self.q.ready_jobs(jobs)),12)
        for j in jobs:
            self.assertEqual(j['ffn_sharing'],'exit' if j['variant']=='S1' else 'adapter32')
            cmd=self.q.build_command(self.plan,j,'/tmp/fresh');option=lambda flag:cmd[cmd.index(flag)+1]
            self.assertEqual(option('--ffn-sharing'),j['ffn_sharing']);self.assertEqual(option('--temporal-sharing'),'shared')
            self.assertEqual(option('--fusion-mode'),'concat');self.assertEqual(option('--classifier-head'),'linear')
            self.assertIn('--no-class-weight',cmd);self.assertIn('--no-auxiliary-entropy',cmd);self.assertIn('--causal',cmd)
            for f in ('--normalization-stats','--class-weight-power','--dev-ids','--adapter-rank'):self.assertNotIn(f,cmd)
            if j['dataset']=='meld':self.assertEqual((j['train_dialogues'],j['train_utterances']),(1152,11098))
        self.assertNotIn('normalization_manifest',self.plan)
    def test_result_checks_reject_weight_z_rank_l_or_parameter_changes(self):
        for j in self.q.make_jobs(self.plan):
            c=self.config(j);proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True,class_weight_verified=True)
            self.q.validate_result(self.plan,j,proof,c)
            for f,v in [('ffn_sharing','adapter16'),('class_weight',True),('normalization_modalities','a'),('temporal_sharing','full'),('seed',2025)]:
                wrong=copy.deepcopy(c);wrong['training'][f]=v
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            wrong=copy.deepcopy(c);wrong['parameter_count']+=1
            with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            wrong=dict(proof,class_weight_verified=False)
            with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,wrong,c)
    def test_gpu_helper_rejects_bad_busy_and_low_memory_devices(self):
        self.assertNotIn(4,self.q.HEALTHY)
        devices={i:dict(uuid=u,free_mib=7000,utilization=0,pids=set()) for i,u in self.q.HEALTHY.items()}
        self.assertIsNone(self.q.select_gpu(self.plan,devices,{}))
        devices[0].update(free_mib=20000,utilization=100,pids={'99'})
        self.assertIsNone(self.q.select_gpu(self.plan,devices,{}))
    def test_reference_and_primary_pairs_never_change_baseline(self):
        c=load('collect_results');refs=c.load_reference(self.plan);self.assertEqual(len(refs),6)
        self.assertTrue(all(r['variant']=='F1_linear' for r in refs))
        rows=[]
        for j in self.q.make_jobs(self.plan):
            rows.append(dict(dataset=j['dataset'],variant=j['variant'],seed=j['seed'],state='completed',weighted_f1=.69 if j['seed']!=42 else .73,accuracy=.7,macro_f1=.5,class_f1=[.4]*len(j['classes']),classes=j['classes']))
        groups,pairs,classes=c.summarize(rows,refs,[0,1,42])
        self.assertEqual({p['comparison'] for p in pairs},{'S1-F1_linear','S2-F1_linear'})
        pair=next(x for x in pairs if x['dataset']=='iemocap' and x['comparison']=='S2-F1_linear')
        self.assertEqual((pair['positive_seeds'],pair['negative_seeds']),(1,2));self.assertFalse(pair['all_positive'])
        rows.pop();groups,_,_=c.summarize(rows,refs,[0,1,42]);g=next(g for g in groups if g['dataset']=='meld' and g['variant']=='S2');self.assertFalse(g['complete']);self.assertIsNone(g['weighted_f1']['sd'])
    def test_all_failures_are_retained_without_fabricating_triplets(self):
        c=load('collect_results');jobs=self.q.make_jobs(self.plan)
        for j in jobs:j.update(state='failed',failure='fixture failure')
        state=dict(state='failed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        summary=c.collect_payload(self.plan,state,{})
        self.assertEqual(len(summary['runs']),12);self.assertEqual(len(summary['reference_runs']),6)
        self.assertIn('failed',c.render_report(summary));self.assertIn('PR',c.render_report(summary))
    def test_complete_mock_collection_checks_both_parameter_deltas(self):
        c=load('collect_results');jobs=self.q.make_jobs(self.plan);artifacts={}
        for j in jobs:
            base=ROOT/'results/dialogue_css_extended_axes_20261210/runs'/f"{j['dataset']}_F1_linear_seed{j['seed']}"
            cfg=self.config(j);cfg['source_commit']='a'*40
            history=json.loads((base/'history.json').read_text());best=json.loads((base/'best_test_metrics.json').read_text())
            proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True,class_weight_verified=True,selected=best)
            artifacts[j['id']]={'config.json':cfg,'history.json':history,'best_test_metrics.json':best,'verification.json':proof};j['state']='completed'
        state=dict(state='completed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        result=c.collect_payload(self.plan,state,artifacts);self.assertEqual(len(result['parameter_checks']),12)
        self.assertTrue(all(g['complete'] for g in result['groups']));self.assertIn('Macro',c.render_report(result))
if __name__=='__main__':unittest.main()
