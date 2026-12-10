"""Protocol checks for the fourteen original-CSS auxiliary/entropy controls."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'experiments/dialogue_css_aux_entropy_20261210'


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


class EntropyQueueTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((HERE/'run_grid.py').is_file(), 'auxiliary/entropy experiment queue is missing')
        spec = importlib.util.spec_from_file_location('entropy_queue', HERE/'run_grid.py')
        self.queue = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.queue)
        self.plan = json.loads((HERE/'plan.json').read_text())

    def baseline_config(self, job):
        cfg = json.loads((ROOT/'results/dialogue_css_staged_capacity_20261209/runs'/f"{job['dataset']}_dim_0/config.json").read_text())
        cfg['model'].update(temporal_modalities='tav', **job['policy'])
        cfg['training'].update(temporal_modalities='tav', **job['policy'])
        cfg['effective_auxiliary_policy'] = job['policy']
        return cfg

    def test_fourteen_unique_fresh_jobs_use_exact_policies_and_original_css_partitions(self):
        jobs = self.queue.make_jobs(self.plan)
        self.assertEqual(len(jobs), 14)
        self.assertEqual(len({j['id'] for j in jobs}), 14)
        self.assertEqual({j['variant'] for j in jobs}, {f'A{i}' for i in range(7)})
        for job in jobs:
            with self.subTest(job=job['id']):
                self.assertEqual(job['policy'], self.queue.POLICIES[job['variant']])
                self.assertEqual(job['state'], 'queued')
                cfg = self.baseline_config(job)
                self.assertEqual(digest(cfg['train_dialogue_ids']), job['train_ids_sha256'])
                self.assertEqual(digest(cfg['test_dialogue_ids']), job['test_ids_sha256'])
                self.assertEqual(len(cfg['train_dialogue_ids']), 1152 if job['dataset']=='meld' else 120)
                self.assertEqual(sum(cfg['train_class_counts']), 11098 if job['dataset']=='meld' else 5810)

    def test_commands_explicitly_fix_run_a_and_never_request_dev_or_custom_splits(self):
        for job in self.queue.make_jobs(self.plan):
            command = self.queue.build_command(self.plan, job, '/tmp/new_run')
            def option(name): return command[command.index(name)+1]
            self.assertEqual(option('--selection'), 'test')
            self.assertEqual(option('--auxiliary-context'), 'projection')
            self.assertEqual(option('--batch-size'), '32')
            self.assertEqual(option('--dropout'), '0.5')
            self.assertEqual(option('--lr-scheduler'), 'cosine')
            self.assertEqual(option('--router-entropy'), job['policy']['router_entropy'])
            self.assertEqual(option('--fusion-entropy'), job['policy']['fusion_entropy'])
            self.assertIn('--no-class-weight', command)
            self.assertIn('--auxiliary-supervision' if job['policy']['auxiliary_supervision'] else '--no-auxiliary-supervision', command)
            for flag in ('--dev-ids','--train-ids','--test-ids'):
                self.assertNotIn(flag, command)

    def test_validation_requires_exact_configuration_data_and_replay(self):
        for job in self.queue.make_jobs(self.plan):
            cfg = self.baseline_config(job)
            result = dict(state='verified', epochs=job['epochs'], test_samples=job['test_utterances'],
                          fresh_prediction_replay_exact=True, lr_schedule_verified=True)
            self.queue.validate_result(self.plan, job, result, cfg)
            for field,value in [('class_weight',True),('auxiliary_context','first_l'),('batch_size',8),('selection','dev')]:
                broken = copy.deepcopy(cfg);broken['training'][field]=value
                with self.assertRaises(AssertionError):self.queue.validate_result(self.plan, job, result, broken)
            broken=copy.deepcopy(cfg);broken['train_dialogue_ids']=broken['train_dialogue_ids'][:-1]
            with self.assertRaises(AssertionError):self.queue.validate_result(self.plan, job, result, broken)
            broken=copy.deepcopy(cfg);broken['effective_auxiliary_policy']={'wrong':'keys'}
            with self.assertRaises(AssertionError):self.queue.validate_result(self.plan, job, result, broken)
            broken=copy.deepcopy(result);broken['fresh_prediction_replay_exact']=False
            with self.assertRaises(AssertionError):self.queue.validate_result(self.plan, job, broken, cfg)

    def test_healthy_admission_can_consolidate_but_rejects_busy_or_full_cards(self):
        self.assertNotIn(4, self.queue.HEALTHY)
        devices={i:dict(uuid=u,free_mib=20000,utilization=0,pids=set()) for i,u in self.queue.HEALTHY.items()}
        own={0:{'11'},1:set()};devices[0]['pids']={'11'}
        self.assertEqual(self.queue.select_gpu(self.plan, devices, own), 0)
        devices[0]['utilization']=100
        self.assertNotEqual(self.queue.select_gpu(self.plan,devices,own),0)
        for device in devices.values():device.update(free_mib=7000)
        self.assertIsNone(self.queue.select_gpu(self.plan,devices,own))
        devices[0].update(free_mib=20000,utilization=0,pids={'11','12','13','14'})
        self.assertIsNone(self.queue.select_gpu(self.plan,devices,own))

    def test_collector_preserves_failures_and_uses_fresh_a4_delta(self):
        spec=importlib.util.spec_from_file_location('entropy_collector',HERE/'collect_results.py')
        collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)
        baselines={d:{name:json.loads((ROOT/'results/dialogue_css_staged_capacity_20261209/runs'/f'{d}_dim_0'/name).read_text())
                      for name in collector.FILES} for d in ('iemocap','meld')}
        jobs=self.queue.make_jobs(self.plan);artifacts={};state=dict(state='completed',plan=self.plan,source_commit='0'*40,jobs={})
        for job in jobs:
            job=dict(job,state='completed');state['jobs'][job['id']]=job
            files=copy.deepcopy(baselines[job['dataset']]);cfg=self.baseline_config(job);cfg['source_commit']=state['source_commit']
            files['config.json']=cfg;artifacts[job['id']]=files
        summary=collector.collect_payload(self.plan,state,artifacts,baselines)
        self.assertEqual(len(summary['runs']),14)
        self.assertTrue(all(r['delta_wf1_pp']==0 for r in summary['runs']))
        self.assertTrue(all(c['exact_metrics'] for c in summary['historical_a4_checks'].values()))
        state['state']='failed';state['jobs']['iemocap_A0'].update(state='failed',failure='deliberate fixture')
        del artifacts['iemocap_A0']
        summary=collector.collect_payload(self.plan,state,artifacts,baselines)
        failure=next(r for r in summary['runs'] if r['id']=='iemocap_A0')
        self.assertEqual(failure['failure'],'deliberate fixture')
        self.assertIsNone(failure['delta_wf1_pp'])
        self.assertIn('failed',collector.render_report(summary))
        state['jobs']['meld_A4'].update(state='failed',failure='anchor fixture');del artifacts['meld_A4']
        summary=collector.collect_payload(self.plan,state,artifacts,baselines)
        self.assertTrue(all(r['delta_wf1_pp'] is None for r in summary['runs'] if r['dataset']=='meld'))
        self.assertEqual(summary['historical_a4_checks']['meld']['state'],'fresh_A4_failed')
        self.assertIn('本批A4失败',collector.render_report(summary))


if __name__=='__main__':unittest.main()
