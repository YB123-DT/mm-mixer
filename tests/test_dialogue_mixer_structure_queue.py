"""Three-seed barriers and paired summaries for structure controls."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/dialogue_css_multiseed_structure_20261210'


def load(name):
    path=HERE/f'{name}.py'
    if not path.exists():raise AssertionError(f'{name} implementation missing')
    spec=importlib.util.spec_from_file_location(f'structure_{name}',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class StructureQueueTests(unittest.TestCase):
    def setUp(self):
        self.q=load('run_grid');self.plan=json.loads((HERE/'plan.json').read_text())

    def test_exact_seeds_variants_commands_and_merged_meld(self):
        jobs=self.q.make_jobs(self.plan)
        self.assertEqual(len(jobs),36);self.assertEqual(len({j['id'] for j in jobs}),36)
        self.assertEqual({j['seed'] for j in jobs},{0,1,42})
        for j in jobs:
            cmd=self.q.build_command(self.plan,j,'/tmp/independent')
            option=lambda x:cmd[cmd.index(x)+1]
            self.assertEqual(option('--seed'),str(j['seed']))
            self.assertEqual(option('--selection'),'test')
            self.assertEqual(option('--batch-size'),'32')
            self.assertEqual(option('--auxiliary-context'),'projection')
            self.assertEqual(option('--dropout'),'0.5')
            self.assertIn('--no-class-weight',cmd)
            self.assertEqual(option('--route-groups'),str(j['structure']['route_groups']))
            if j['dataset']=='meld':self.assertEqual((j['train_dialogues'],j['train_utterances']),(1152,11098))
            for flag in ('--dev-ids','--train-ids','--test-ids'):self.assertNotIn(flag,cmd)
            self.assertIn('--no-dynamic-modality' if j['variant']=='static_m' else '--dynamic-modality',cmd)

    def test_baseline_barrier_ignores_score_sign(self):
        jobs=self.q.make_jobs(self.plan)
        self.assertEqual(len(self.q.ready_jobs(jobs)),24)
        for j in jobs:
            if j['stage']=='baseline':j.update(state='completed',result={'selected':{'weighted_f1':.01 if j['variant']=='A4' else .99}})
        ready=self.q.ready_jobs(jobs)
        self.assertEqual(len(ready),12);self.assertEqual({j['stage'] for j in ready},{'upgrade'})

    def test_failed_baseline_blocks_upgrades_without_deadlock(self):
        jobs=self.q.make_jobs(self.plan)
        for j in jobs:
            if j['stage']=='baseline':j['state']='completed'
        jobs[0]['state']='failed'
        self.assertEqual(self.q.ready_jobs(jobs),[])
        self.assertEqual(self.q.block_upgrades(jobs),12)
        self.assertTrue(all(j['state'] in self.q.TERMINAL for j in jobs))
        self.assertTrue(all(j['state']=='blocked' for j in jobs if j['stage']=='upgrade'))

    def test_validation_rejects_wrong_seed_or_structure_and_accepts_effective_policy(self):
        for j in self.q.make_jobs(self.plan):
            old=json.loads((ROOT/'results/dialogue_css_staged_capacity_20261209/runs'/f"{j['dataset']}_dim_0/config.json").read_text())
            old['model'].update(**j['policy'],**j['structure'],dynamic_modality=j['dynamic_modality'],temporal_modalities='tav')
            old['training'].update(**j['policy'],**j['structure'],dynamic_modality=j['dynamic_modality'],temporal_modalities='tav',seed=j['seed'])
            old['effective_auxiliary_policy']=j['policy'];old['effective_structure_policy']=j['structure']
            proof={'state':'verified','epochs':j['epochs'],'test_samples':j['test_utterances'],'fresh_prediction_replay_exact':True,'lr_schedule_verified':True}
            self.q.validate_result(self.plan,j,proof,old)
            for field,value in [('seed',2025),('class_weight',True),('selection','dev')]:
                bad=copy.deepcopy(old);bad['training'][field]=value
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,bad)
            bad=copy.deepcopy(old);bad['effective_structure_policy']={}
            with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,bad)

    def test_gpu_selection_rejects_bad_busy_and_full_cards(self):
        self.assertNotIn(4,self.q.HEALTHY)
        devices={i:dict(uuid=u,free_mib=20000,utilization=0,pids=set()) for i,u in self.q.HEALTHY.items()}
        own={0:{'1'}};devices[0]['pids']={'1'}
        self.assertEqual(self.q.select_gpu(self.plan,devices,own),0)
        devices[0]['utilization']=100;self.assertNotEqual(self.q.select_gpu(self.plan,devices,own),0)
        for v in devices.values():v['free_mib']=7000
        self.assertIsNone(self.q.select_gpu(self.plan,devices,own))

    def test_paired_statistics_preserve_negative_seed_and_incomplete_triplet(self):
        c=load('collect_results');rows=[]
        for d in ('iemocap','meld'):
            for seed in (0,1,42):
                for variant in self.plan['variants']:
                    score=.7 if variant=='A4' else .69
                    if d=='meld' and seed==42 and variant=='A0':score=.71
                    rows.append(dict(dataset=d,variant=variant,seed=seed,state='completed',weighted_f1=score,accuracy=score))
        groups,pairs=c.summarize(rows,[0,1,42])
        pair=next(p for p in pairs if p['dataset']=='meld' and p['comparison']=='A4-A0')
        self.assertEqual(pair['positive_seeds'],2);self.assertEqual(pair['negative_seeds'],1)
        self.assertFalse(pair['all_positive']);self.assertEqual(pair['n'],3)
        self.assertAlmostEqual(pair['weighted_f1']['mean_pp'],1/3)
        self.assertIsNotNone(pair['weighted_f1']['sd_pp'])
        rows=rows[:-1];groups,_=c.summarize(rows,[0,1,42])
        group=next(g for g in groups if g['dataset']=='meld' and g['variant']=='M_upgrade')
        self.assertFalse(group['complete']);self.assertIsNone(group['weighted_f1']['sd'])

    def test_collector_retains_failed_baseline_and_blocked_upgrades(self):
        c=load('collect_results');jobs=self.q.make_jobs(self.plan)
        for j in jobs:
            if j['stage']=='baseline':j.update(state='failed',failure='synthetic baseline failure')
        self.assertEqual(self.q.block_upgrades(jobs),12)
        state=dict(state='failed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        summary=c.collect_payload(self.plan,state,{})
        self.assertEqual(len(summary['runs']),36)
        self.assertFalse(summary['baseline_positivity']['all_positive'])
        self.assertEqual(summary['baseline_positivity']['observed_pairs'],0)
        self.assertTrue(all(g['weighted_f1']['sd'] is None for g in summary['groups']))
        report=c.render_report(summary)
        self.assertIn('blocked',report);self.assertIn('负0',report)


if __name__=='__main__':unittest.main()
