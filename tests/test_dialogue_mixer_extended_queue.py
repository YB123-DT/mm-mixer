"""Frozen protocols, staged dispatch and paired summaries for extended axes."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/dialogue_css_extended_axes_20261210'

def load(name):
    path=HERE/f'{name}.py'
    if not path.exists():raise AssertionError(f'{name} implementation missing')
    spec=importlib.util.spec_from_file_location('extended_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class ExtendedQueueTests(unittest.TestCase):
    def setUp(self):
        self.q=load('run_grid');self.plan=json.loads((HERE/'plan.json').read_text());self.manifest=self.fake_manifest()
    def fake_manifest(self):
        return {'state':'verified','datasets':{d:{'path':v['normalization_path'],'sha256':('a' if d=='iemocap' else 'b')*64,
         'dataset':d,'feature_sha256':v['pickle_sha256'],'fit_ids_sha256':v['normalization_fit_ids_sha256'],
         'fit_dialogues':v['normalization_fit_dialogues'],'fit_utterances':v['normalization_fit_utterances'],
         'counts':{'t':v['normalization_fit_utterances'],'a':v['normalization_fit_utterances'],'v':100},
         'fit_scope':v['normalization_fit_scope'],'epsilon':1e-6,'missing_threshold':1e-6}
         for d,v in self.plan['datasets'].items()}}
    def jobs(self):return self.q.make_jobs(self.plan,self.manifest)
    def config(self,j):
        old=json.loads((ROOT/'results/dialogue_css_clean_matrix_20261210/runs'/f"{j['dataset']}_C1_seed{j['seed']}/config.json").read_text())
        extra={k:j[k] for k in ('fusion_mode','classifier_head','static_groups','temporal_sharing')}
        old['model'].update(extra);old['training'].update(extra,seed=j['seed'],normalization_stats=j['normalization_stats'],normalization_modalities=j['normalization_modalities'])
        old['effective_fusion_policy']={k:j[k] for k in ('fusion_mode','classifier_head')}
        old['effective_static_groups']=j['static_groups'];old['effective_temporal_sharing']=j['temporal_sharing']
        old['normalization']=None
        if j['normalization_modalities']:
            m=self.manifest['datasets'][j['dataset']]
            old['normalization']={k:m[k] for k in ('path','sha256','dataset','feature_sha256','fit_ids_sha256','epsilon','missing_threshold','counts')}
            fit_ids=old['train_dialogue_ids'] if j['dataset']=='iemocap' else json.loads((ROOT/'experiments/dialogue_css_restructure_20261210/splits/meld.json').read_text())['train']
            old['normalization'].update(modalities=j['normalization_modalities'],fit_scope='explicit_training_subset',test_statistics_used=False,fit_dialogue_ids=fit_ids,input_dims=j['input_dims'])
        return old
    def test_eightyfour_fresh_jobs_priorities_and_exact_flags(self):
        jobs=self.jobs();self.assertEqual(len(jobs),84);self.assertEqual(len({j['id'] for j in jobs}),84)
        self.assertEqual([sum(j['stage']==s for j in jobs) for s in (0,1,2)],[48,12,24])
        self.assertEqual({j['seed'] for j in jobs},{0,1,42})
        for j in jobs:
            cmd=self.q.build_command(self.plan,j,'/tmp/fresh');option=lambda f:cmd[cmd.index(f)+1]
            self.assertIn('--no-auxiliary-entropy',cmd);self.assertIn('--no-auxiliary-supervision',cmd);self.assertIn('--no-dynamic-modality',cmd)
            self.assertEqual(option('--modality-mixing'),'static');self.assertEqual(option('--fusion-mode'),j['fusion_mode']);self.assertEqual(option('--classifier-head'),j['classifier_head'])
            self.assertEqual(option('--static-groups'),str(j['static_groups']));self.assertEqual(option('--temporal-sharing'),j['temporal_sharing'])
            self.assertEqual(option('--selection'),'test');self.assertEqual(option('--batch-size'),'32')
            self.assertNotIn('--dev-ids',cmd)
            if j['normalization_modalities']:
                self.assertEqual(option('--normalization-stats'),j['normalization_stats']);self.assertEqual(option('--normalization-modalities'),j['normalization_modalities'])
            else:self.assertNotIn('--normalization-stats',cmd)
            if j['dataset']=='meld':self.assertEqual((j['train_dialogues'],j['train_utterances']),(1152,11098))
    def test_stage_barriers_use_completion_not_positive_scores(self):
        jobs=self.jobs();self.assertEqual(len(self.q.ready_jobs(jobs)),48)
        for j in jobs:
            if j['stage']==0:j.update(state='completed',score_delta=-9.)
        self.assertEqual(len(self.q.ready_jobs(jobs)),12)
        jobs[0]['state']='verifying';self.assertEqual(self.q.ready_jobs(jobs),[])
        jobs[0]['state']='failed';self.assertEqual(self.q.block_dependent_jobs(jobs),36)
        self.assertTrue(all(j['state']=='blocked' for j in jobs if j['stage']>0))
    def test_manifest_rejects_wrong_fit_population_feature_or_stats_hash(self):
        self.q.validate_normalization_manifest(self.plan,self.manifest,check_files=False)
        for dataset in ('iemocap','meld'):
            for key,value in [('feature_sha256','f'*64),('fit_ids_sha256','f'*64),('fit_dialogues',999),('fit_scope','test')]:
                wrong=copy.deepcopy(self.manifest);wrong['datasets'][dataset][key]=value
                with self.assertRaises(AssertionError):self.q.validate_normalization_manifest(self.plan,wrong,check_files=False)
        self.assertEqual(self.plan['datasets']['meld']['normalization_fit_utterances'],9989)
        self.assertEqual(self.plan['datasets']['meld']['normalization_fit_scope'],'official_train_only')
    def test_effective_configuration_proof_and_normalization_checked(self):
        for j in self.jobs():
            cfg=self.config(j);proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,lr_schedule_verified=True,normalization_verified=bool(j['normalization_modalities']))
            self.q.validate_result(self.plan,j,proof,cfg)
            for field,value in [('fusion_mode','wrong'),('seed',2025),('class_weight',True),('normalization_modalities','bad')]:
                wrong=copy.deepcopy(cfg);wrong['training'][field]=value
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
            if j['normalization_modalities']:
                wrong=copy.deepcopy(cfg);wrong['normalization']['sha256']='f'*64
                with self.assertRaises(AssertionError):self.q.validate_result(self.plan,j,proof,wrong)
    def test_pairing_preserves_reversals_and_incomplete_triplets(self):
        c=load('collect_results');rows=[]
        for d in ('iemocap','meld'):
            for v in self.plan['variants']:
                for seed in (0,1,42):
                    score=.7 if v=='F0' else (.72 if seed==42 else .69)
                    rows.append(dict(dataset=d,variant=v,seed=seed,state='completed',weighted_f1=score,accuracy=score))
        groups,pairs=c.summarize(rows,[0,1,42],tuple(self.plan['variants']))
        p=next(p for p in pairs if p['dataset']=='meld' and p['comparison']=='M16-F0')
        self.assertEqual((p['positive_seeds'],p['negative_seeds']),(1,2));self.assertFalse(p['all_positive'])
        rows.pop();groups,_=c.summarize(rows,[0,1,42],tuple(self.plan['variants']));g=next(g for g in groups if g['dataset']=='meld' and g['variant']=='L_full');self.assertFalse(g['complete']);self.assertIsNone(g['weighted_f1']['sd'])
    def test_all_failures_and_blocks_are_retained(self):
        c=load('collect_results');jobs=self.jobs()
        for j in jobs:j.update(state='failed' if j['stage']==0 else 'blocked',failure='testfailure')
        state=dict(state='failed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        s=c.collect_payload(self.plan,state,{})
        self.assertEqual(len(s['runs']),84);self.assertTrue(all(not g['complete'] for g in s['groups']))
        self.assertIn('blocked',c.render_report(s));self.assertIn('F1_linear',c.render_report(s))

    def test_complete_collection_checks_structural_parameter_counts(self):
        c=load('collect_results');jobs=self.jobs();artifacts={}
        for j in jobs:
            base=ROOT/'results/dialogue_css_clean_matrix_20261210/runs'/f"{j['dataset']}_C1_seed{j['seed']}"
            cfg=self.config(j);cfg['source_commit']='a'*40
            cfg['parameter_count']+=c.PARAMETER_DELTAS.get(j['variant'],0)
            history=json.loads((base/'history.json').read_text());best=json.loads((base/'best_test_metrics.json').read_text())
            proof=dict(state='verified',epochs=j['epochs'],test_samples=j['test_utterances'],fresh_prediction_replay_exact=True,
                       lr_schedule_verified=True,normalization_verified=bool(j['normalization_modalities']),selected=best)
            artifacts[j['id']]={'config.json':cfg,'history.json':history,'best_test_metrics.json':best,'verification.json':proof};j['state']='completed'
        state=dict(state='completed',plan=self.plan,source_commit='a'*40,jobs={j['id']:j for j in jobs})
        summary=c.collect_payload(self.plan,state,artifacts)
        self.assertEqual(len(summary['runs']),84);self.assertTrue(all(g['complete'] for g in summary['groups']))
        self.assertEqual(len(summary['parameter_checks']),60);self.assertTrue(all(c['exact_metrics'] for c in summary['historical_f0_checks']))
        wrong=copy.deepcopy(artifacts);name=next(j['id'] for j in jobs if j['variant']=='M16');wrong[name]['config.json']['parameter_count']+=1
        with self.assertRaises(AssertionError):c.collect_payload(self.plan,state,wrong)

    def test_real_statistics_fitter_uses_only_locked_training_subset(self):
        import contextlib,io,os,pickle,sys,tempfile
        from unittest.mock import patch
        import numpy as np
        fit=load('fit_normalization')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=copy.deepcopy(self.plan);plan['root']=str(root);plan['code_root']=str(ROOT)
            plan['normalization_manifest']=str(root/'normalization_manifest.json');plan['normalization_fit_ids_file']=str(root/'ids.json')
            (root/'source_commit.txt').write_text('a'*40+'\n');selected={};sources={}
            for dataset in ('iemocap','meld'):
                train=[1,2];test=[3];labels={i:[0,1] for i in train+test};ids={i:[f'{i}_0',f'{i}_1'] for i in labels}
                speakers={i:np.eye(2 if dataset=='iemocap' else 9,dtype=np.float32)[:2] for i in labels}
                dims=plan['datasets'][dataset]['input_dims'];features={}
                for m,width in dims.items():
                    features[m]={i:np.full((2,width),float(i*100),dtype=np.float32) for i in labels}
                    features[m][1][0].fill(1.);features[m][1][1].fill(3.)
                features['v'][1][1].fill(0.)
                objects=[ids,speakers,labels,features['t'],{}, {}, {},features['a'],features['v'],{},train,test]
                if dataset=='meld':objects.append(None)
                path=root/f'{dataset}.pkl';path.write_bytes(pickle.dumps(objects));digest=hashlib.sha256(path.read_bytes()).hexdigest();sources[path]=digest
                selected[dataset]=[1];v=plan['datasets'][dataset]
                v.update(pickle=str(path),pickle_sha256=digest,train_dialogues=2,train_ids_sha256=self.q.ids_digest(train),
                         normalization_path=str(root/'normalization'/f'{dataset}.json'),normalization_fit_scope='locked_training_subset',
                         normalization_fit_ids_sha256=self.q.fit_ids_digest([1]),normalization_fit_dialogues=1,normalization_fit_utterances=2)
            (root/'ids.json').write_text(json.dumps(selected));(root/'plan.json').write_text(json.dumps(plan))
            argv=['fit_normalization.py','--plan',str(root/'plan.json'),'--code',str(ROOT)]
            with patch.object(sys,'argv',argv),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':''}),contextlib.redirect_stdout(io.StringIO()):fit.main()
            manifest=json.loads((root/'normalization_manifest.json').read_text());self.q.validate_normalization_manifest(plan,manifest)
            for dataset in ('iemocap','meld'):
                stat=json.loads(Path(plan['datasets'][dataset]['normalization_path']).read_text())
                self.assertEqual(stat['fit_dialogue_ids'],[1]);self.assertAlmostEqual(stat['modalities']['t']['mean'][0],2.)
                self.assertAlmostEqual(stat['modalities']['a']['std'][0],1.);self.assertEqual(stat['modalities']['v']['count'],1)
            for path,digest in sources.items():self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)
            with patch.object(sys,'argv',argv),self.assertRaises(FileExistsError):fit.main()

if __name__=='__main__':unittest.main()
