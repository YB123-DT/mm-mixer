"""CPU-only barriers, reuse and shared-parameter selection for staged Run A tuning."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT/'experiments/dialogue_css_staged_capacity_20261209'


def load_queue():
    spec = importlib.util.spec_from_file_location('_staged_capacity_tests', EXPERIMENT/'run_grid.py')
    module = importlib.util.module_from_spec(spec)
    with patch('subprocess.Popen', side_effect=AssertionError('import launched training')), \
         patch('subprocess.check_output', side_effect=AssertionError('import queried hardware')):
        spec.loader.exec_module(module)
    return module


QUEUE = load_queue()
PLAN = json.loads((EXPERIMENT/'plan.json').read_text())
DATASETS = ('iemocap', 'meld')
GRIDS = {'dim': ('dim', [256,384,512]), 'layers': ('layers', [2,3,4]),
         'dropout': ('dropout', [.3,.4,.5]),
         'auxiliary': ('auxiliary_weight', [.1,.2,.3,.5]),
         'modality': ('modality_dropout', [0.,.1,.15])}


def finish(job, score=.7):
    job.update(state='completed', output='/isolated/'+job['id'],
               result={'state':'verified','fresh_prediction_replay_exact':True,
                       'lr_schedule_verified':True,'epochs':job['epochs'],
                       'selected':{'weighted_f1':score,'accuracy':score+.01,'epoch':3}})
    return job


def references():
    result=[]
    for ds in DATASETS:
        for job in QUEUE.make_stage_jobs(PLAN,ds,'dim'):
            if job['dim']==256 or (ds=='iemocap' and job['dim']==512):
                job=finish(job)
                job['id']='prior_'+job['id']
                job['state']='reused'
                result.append(job)
    return result


def state_with_refs():
    return QUEUE.initial_state(deepcopy(PLAN),deepcopy(references()))


def records(state, dataset, stage):
    return [j for j in state['jobs'].values() if j['dataset']==dataset and j['stage']==stage]


def complete_stage(state,dataset,stage,score=.7):
    current=records(state,dataset,stage)
    if not current:
        raise AssertionError(f'missing stage {dataset}/{stage}')
    for job in current:
        if job['state']=='queued':
            finish(job,score)
    QUEUE.advance_phases(state)


def option(command,name):
    if command.count(name)!=1:
        raise AssertionError(f'expected exactly one {name}')
    return command[command.index(name)+1]


class StagedCapacityTests(unittest.TestCase):
    def test_stage_grids_are_one_dimensional_and_preserve_protocol(self):
        for ds in DATASETS:
            anchor=finish(QUEUE.make_stage_jobs(PLAN,ds,'dim')[0])
            for stage,(parameter,values) in GRIDS.items():
                with self.subTest(dataset=ds,stage=stage):
                    jobs=QUEUE.make_stage_jobs(PLAN,ds,stage,anchor if stage!='dim' else None)
                    self.assertEqual([job[parameter] for job in jobs],values)
                    self.assertEqual(len({job['id'] for job in jobs}),len(values))
                    for job in jobs:
                        self.assertEqual(job['dataset'],ds)
                        self.assertEqual(job['stage'],stage)
                        self.assertEqual(job['batch_size'],32)
                        self.assertEqual(job['epochs'],100 if ds=='iemocap' else 50)
                        self.assertEqual(job['lr'],5e-4 if ds=='iemocap' else 3e-4)
                        self.assertEqual(job['seed'],2025)
                        for other in ('dim','layers','dropout','auxiliary_weight','modality_dropout'):
                            if other!=parameter:
                                self.assertEqual(job[other],anchor[other])
                        command=QUEUE.build_command(PLAN,job,Path('/isolated/new'))
                        self.assertEqual(option(command,'--batch-size'),'32')
                        self.assertEqual(option(command,'--lr-scheduler'),'cosine')
                        self.assertEqual(option(command,'--auxiliary-context'),'projection')
                        for flag in ('--causal','--no-class-weight','--separate-auxiliary-mask',
                                     '--temporal-axis','--speaker-decoupling','--dynamic-modality','--auxiliary-entropy'):
                            self.assertEqual(command.count(flag),1)
                        self.assertEqual(float(option(command,'--'+parameter.replace('_','-'))),job[parameter])

    def test_signature_captures_only_effective_run_configuration(self):
        job=QUEUE.make_stage_jobs(PLAN,'iemocap','dim')[0]
        changed=deepcopy(job)
        changed.update(id='alias',stage='layers',state='completed',output='/another/path')
        self.assertEqual(QUEUE.signature(job),QUEUE.signature(changed))
        for key in ('dataset','dim','layers','dropout','auxiliary_weight','modality_dropout','lr','batch_size','epochs','seed'):
            changed=deepcopy(job)
            changed[key]=('meld' if key=='dataset' else job[key]+1)
            with self.subTest(parameter=key):
                self.assertNotEqual(QUEUE.signature(job),QUEUE.signature(changed))

    def test_initial_reference_reuse_and_gpu_whitelist(self):
        state=state_with_refs()
        self.assertEqual(len(state['jobs']),6)
        reused=[j for j in state['jobs'].values() if j['state']=='reused']
        self.assertEqual({(j['dataset'],j['dim']) for j in reused},
                         {('iemocap',256),('iemocap',512),('meld',256)})
        self.assertEqual(sum(j['state']=='queued' for j in state['jobs'].values()),3)
        allowed={g['index']:g['uuid'] for g in PLAN['gpus']}
        self.assertNotIn(4,allowed)
        self.assertEqual(allowed,QUEUE.HEALTHY)
        self.assertTrue({2,3,5,7}.issubset(allowed))

    def test_stage_winner_rejects_unfinished_candidates_and_uses_grid_tie_order(self):
        jobs=[finish(j) for j in QUEUE.make_stage_jobs(PLAN,'iemocap','dim')]
        self.assertEqual(QUEUE.select_stage_winner(list(reversed(jobs)))['candidate_index'],0)
        jobs[1]['result']['selected']['weighted_f1']=.72
        self.assertEqual(QUEUE.select_stage_winner(jobs)['candidate_index'],1)
        for status in ('queued','running','verifying','failed'):
            bad=deepcopy(jobs);bad[2]['state']=status
            with self.subTest(status=status),self.assertRaises(ValueError):
                QUEUE.select_stage_winner(bad)
        with self.assertRaises(ValueError):
            QUEUE.select_stage_winner([])

    def test_capacity_stages_wait_for_every_candidate_and_advance_datasets_independently(self):
        for status in ('queued','running','verifying'):
            state=state_with_refs()
            active=records(state,'iemocap','dim')
            active[1]['state']=status
            before=deepcopy(state)
            QUEUE.advance_phases(state)
            self.assertEqual(state,before)
        state=state_with_refs()
        complete_stage(state,'iemocap','dim')
        self.assertEqual(len(records(state,'iemocap','layers')),3)
        self.assertFalse(records(state,'meld','layers'))
        self.assertEqual(sum(j['state']=='reused' for j in records(state,'iemocap','layers')),1)
        before=deepcopy(state)
        QUEUE.advance_phases(state)
        self.assertEqual(state,before)

    def test_shared_auxiliary_waits_for_both_datasets_to_finish_dropout(self):
        state=state_with_refs()
        for stage in ('dim','layers','dropout'):
            complete_stage(state,'iemocap',stage)
        self.assertFalse(records(state,'iemocap','auxiliary'))
        self.assertFalse(records(state,'meld','auxiliary'))
        for stage in ('dim','layers','dropout'):
            complete_stage(state,'meld',stage)
        for ds in DATASETS:
            self.assertEqual(len(records(state,ds,'auxiliary')),4)
        before=deepcopy(state)
        QUEUE.advance_phases(state)
        self.assertEqual(state,before)

    def test_shared_selection_balances_datasets_and_obeys_tie_rules(self):
        by_ds={}
        for ds in DATASETS:
            anchor=finish(QUEUE.make_stage_jobs(PLAN,ds,'dim')[0])
            by_ds[ds]=[finish(j, .70 if ds=='iemocap' else .65)
                       for j in QUEUE.make_stage_jobs(PLAN,ds,'auxiliary',anchor)]
        # A large IEMOCAP gain with a MELD loss loses to a gain on both datasets.
        for job,score in zip(by_ds['iemocap'],(.75,.72,.70,.68)):
            job['result']['selected']['weighted_f1']=score
        for job,score in zip(by_ds['meld'],(.62,.67,.65,.69)):
            job['result']['selected']['weighted_f1']=score
        self.assertEqual(QUEUE.select_shared(by_ds,'auxiliary_weight',.3),.2)
        # Exact ties prefer the unchanged default recipe.
        for ds,jobs in by_ds.items():
            for job in jobs:
                job['result']['selected']['weighted_f1']=.70 if ds=='iemocap' else .65
        self.assertEqual(QUEUE.select_shared(by_ds,'auxiliary_weight',.3),.3)
        incomplete=deepcopy(by_ds);incomplete['meld'][0]['state']='running'
        with self.assertRaises(ValueError):
            QUEUE.select_shared(incomplete,'auxiliary_weight',.3)
        with self.assertRaises(ValueError):
            QUEUE.select_shared({'iemocap':by_ds['iemocap']},'auxiliary_weight',.3)

    def test_complete_pipeline_has_shared_final_recipe_and_no_duplicate_training(self):
        state=state_with_refs()
        trained=[]
        for _ in range(12):
            queued=[j for j in state['jobs'].values() if j['state']=='queued']
            for job in queued:
                trained.append(QUEUE.signature(job))
                finish(job)
            before=deepcopy(state)
            QUEUE.advance_phases(state)
            if not queued and state==before:
                break
        self.assertEqual(len(state['jobs']),32)
        self.assertEqual(len(trained),21)
        self.assertEqual(len(set(trained)),21)
        self.assertEqual(sum(j['state']=='reused' for j in state['jobs'].values()),11)
        self.assertTrue(all(j['state'] in ('completed','reused') for j in state['jobs'].values()))
        self.assertEqual(state['shared']['auxiliary_weight'],.3)
        self.assertEqual(state['shared']['modality_dropout'],.1)
        for ds in DATASETS:
            self.assertEqual(len(records(state,ds,'modality')),3)
            self.assertTrue(all(j['auxiliary_weight']==.3 for j in records(state,ds,'modality')))
        before=deepcopy(state)
        QUEUE.advance_phases(state)
        self.assertEqual(state,before)

    def test_shared_ties_use_worst_dataset_then_default_then_numeric_order(self):
        def candidates(stage, values):
            return {ds:[finish(job, score) for job,score in zip(
                QUEUE.make_stage_jobs(PLAN,ds,stage,
                                      finish(QUEUE.make_stage_jobs(PLAN,ds,'dim')[0])), scores)]
                    for ds,scores in values.items()}
        # Both candidates improve the mean by .01, but .2 avoids a dataset loss.
        values={'iemocap':(.73,.71,.70,.60), 'meld':(.64,.66,.65,.60)}
        by_ds=candidates('auxiliary',values)
        self.assertEqual(QUEUE.select_shared(by_ds,'auxiliary_weight',.3),.2)
        # Equal non-default gains/worst gains select the smaller parameter.
        by_ds=candidates('auxiliary',{'iemocap':(.72,.72,.70,.60),
                                     'meld':(.67,.67,.65,.60)})
        self.assertEqual(QUEUE.select_shared(by_ds,'auxiliary_weight',.3),.1)
        by_ds=candidates('modality',{'iemocap':(.70,.70,.70),
                                    'meld':(.65,.65,.65)})
        self.assertEqual(QUEUE.select_shared(by_ds,'modality_dropout',.1),.1)

    def test_shared_phase_waits_for_last_verifier_and_uses_same_lambda_on_both_datasets(self):
        state=state_with_refs()
        for stage in ('dim','layers','dropout'):
            for ds in DATASETS:
                complete_stage(state,ds,stage)
        for ds,scores in {'iemocap':(.75,.72,.70,.68),
                          'meld':(.62,.67,.65,.69)}.items():
            for job,score in zip(records(state,ds,'auxiliary'),scores):
                if job['state']=='queued':finish(job,score)
                else:job['result']['selected']['weighted_f1']=score
        waiting=records(state,'meld','auxiliary')[-1]
        waiting['state']='verifying'
        QUEUE.advance_phases(state)
        self.assertFalse(records(state,'iemocap','modality'))
        self.assertFalse(records(state,'meld','modality'))
        waiting['state']='completed'
        QUEUE.advance_phases(state)
        self.assertEqual(state['shared']['auxiliary_weight'],.2)
        for ds in DATASETS:
            self.assertTrue(all(j['auxiliary_weight']==.2 for j in records(state,ds,'modality')))
            self.assertEqual(sum(j['state']=='reused' for j in records(state,ds,'modality')),1)

    def test_failed_shared_candidate_blocks_final_recipe_without_launching_modality(self):
        state=state_with_refs()
        for stage in ('dim','layers','dropout'):
            for ds in DATASETS:complete_stage(state,ds,stage)
        for ds in DATASETS:
            for job in records(state,ds,'auxiliary'):
                if job['state']=='queued':finish(job)
        records(state,'meld','auxiliary')[-1]['state']='failed'
        QUEUE.advance_phases(state)
        self.assertEqual(set(state['phases'].values()),{'blocked'})
        self.assertFalse(any(j['stage']=='modality' for j in state['jobs'].values()))
        self.assertNotIn('auxiliary_weight',state['shared'])

    def test_failed_capacity_preserves_other_branch_and_blocks_shared_stages(self):
        state=state_with_refs()
        failed=next(j for j in records(state,'iemocap','dim') if j['state']=='queued')
        failed['state']='failed'
        QUEUE.advance_phases(state)
        self.assertFalse(records(state,'iemocap','layers'))
        for stage in ('dim','layers','dropout'):
            complete_stage(state,'meld',stage)
        self.assertFalse(records(state,'iemocap','auxiliary'))
        self.assertFalse(records(state,'meld','auxiliary'))
        self.assertIn('blocked',set(state['phases'].values()))
        before=deepcopy(state)
        QUEUE.advance_phases(state)
        self.assertEqual(state,before)


if __name__=='__main__':
    unittest.main()
