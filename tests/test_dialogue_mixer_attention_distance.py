"""Attention distance uses original dialogue positions and explicit row denominators."""
import importlib.util
from pathlib import Path
import unittest

import torch

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'experiments/dialogue_css_causal_conv_20261210/attention_distance.py'


def load():
    if not SCRIPT.exists():raise AssertionError('attention-distance diagnostic is missing')
    spec=importlib.util.spec_from_file_location('distance_diagnostic',SCRIPT)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


class AttentionDistanceTests(unittest.TestCase):
    def test_absolute_distance_missing_gap_long_prefix_uniform_and_denominators(self):
        m=load();length=6
        active=torch.tensor([[True,False,False,False,True,False]])
        valid=torch.ones(1,length,dtype=torch.bool)
        allowed=active[:,:,None]&active[:,None,:]&torch.ones(length,length,dtype=torch.bool).tril()
        weights=torch.zeros(1,2,length,length)
        weights[:,:,0,0]=1.;weights[:,:,4,0]=.75;weights[:,:,4,4]=.25
        a=m.DistanceAccumulator()
        a.add(0,'v','intra',weights,allowed,active,valid,torch.tensor([.1,.2]))
        rows=a.records();r=next(r for r in rows if r['cohort']=='long_prefix' and r['head']==0)
        self.assertEqual(r['active_queries'],1);self.assertEqual(r['rows_with_keys'],1)
        self.assertEqual(r['eligible_queries_t1'],0);self.assertEqual(r['eligible_queries_t4plus'],1)
        self.assertAlmostEqual(r['mass_t0'],.25);self.assertAlmostEqual(r['mass_t4plus'],.75)
        self.assertAlmostEqual(r['uniform_mass_t4plus'],.5)
        self.assertEqual(r['history_fraction_t4plus'],1.);self.assertEqual(r['history_weighted_mean_lag'],4.)
        r=next(r for r in rows if r['cohort']=='all_valid' and r['head']==0)
        self.assertEqual(r['valid_queries'],6);self.assertEqual(r['active_queries'],2)
        self.assertEqual(r['missing_queries'],4);self.assertEqual(r['no_history_queries'],1)
        self.assertAlmostEqual(r['mass_t0'],.625);self.assertAlmostEqual(r['mass_t4plus'],.375)

    def test_empty_relation_rows_excluded_and_gate_fallback_matches_original(self):
        m=load();raw=torch.tensor([[-20.],[0.],[-20.],[20.]])
        first=torch.tensor([[1],[1],[0],[0]],dtype=torch.bool)
        second=torch.tensor([[0],[1],[1],[0]],dtype=torch.bool)
        torch.testing.assert_close(m.effective_gate(raw,first,second),torch.tensor([[1.],[.5],[0.],[0.]]))
        active=torch.tensor([[True,True]]);valid=active.clone();allowed=torch.zeros(1,2,2,dtype=torch.bool)
        weights=torch.zeros(1,1,2,2);a=m.DistanceAccumulator()
        a.add(0,'t','inter',weights,allowed,active,valid,torch.tensor([.1]))
        r=next(r for r in a.records() if r['cohort']=='all_valid')
        self.assertEqual(r['empty_relation_queries'],2);self.assertEqual(r['rows_with_keys'],0)
        self.assertIsNone(r['mass_t0']);self.assertIsNone(r['history_fraction_t1'])

    def test_bad_future_attention_rejected(self):
        m=load();active=torch.ones(1,3,dtype=torch.bool);allowed=torch.ones(1,3,3,dtype=torch.bool).tril()
        a=m.DistanceAccumulator();bad=torch.eye(3).reshape(1,1,3,3);bad[0,0,0,0]=.9;bad[0,0,0,1]=.1
        with self.assertRaises(AssertionError):a.add(0,'t','intra',bad,allowed,active,active,torch.tensor([.1]))

    def test_observing_hooks_preserve_real_temporal_forward_and_single_invocation(self):
        m=load()
        from dialogue_mixer.model import MixerConfig,SpeakerTemporalMixing
        torch.manual_seed(17);cfg=MixerConfig(dataset='meld',dim=8,heads=2,dropout=0.,attention_dropout=.1,temporal_upgrade=True)
        layer=SpeakerTemporalMixing(cfg).eval();value=torch.randn(1,6,3,8)
        available=torch.ones(1,6,3,dtype=torch.bool);available[:,2,2]=False
        value=value*available.unsqueeze(-1)
        speakers=torch.nn.functional.one_hot(torch.tensor([[0,0,1,0,1,1]]),2).float()
        expected=layer(value,available,speakers)
        a=m.DistanceAccumulator();observer=m.TemporalObserver(layer,0,a)
        observer.set_valid(torch.ones(1,6,dtype=torch.bool))
        actual=layer(value,available,speakers);observer.close()
        torch.testing.assert_close(expected,actual,rtol=0,atol=0)
        self.assertEqual(observer.calls,1);self.assertEqual(observer.attention_calls,2)
        rows=a.records();self.assertEqual(len(rows),2*3*2*3)
        mixed=next(r for r in rows if r['cohort']=='all_valid' and r['modality']=='v' and r['head']==0 and r['relation']=='gate_mixed')
        self.assertEqual(mixed['active_queries'],5);self.assertAlmostEqual(sum(mixed['mass_'+b] for b in m.BUCKETS),1.,places=6)

    def test_heads_history_lag_not_collapsed_and_fullhead_pooling_explicit(self):
        m=load();active=torch.ones(1,6,dtype=torch.bool);allowed=torch.ones(1,6,6,dtype=torch.bool).tril()
        w=torch.eye(6).repeat(1,2,1,1);w[0,0,5]=0;w[0,0,5,4]=1;w[0,1,5]=0;w[0,1,5,0]=1
        a=m.DistanceAccumulator();a.add(0,'t','intra',w,allowed,active,active,torch.tensor([.01,.5]))
        rows=a.records();heads={r['head']:r for r in rows if r['cohort']=='all_valid'}
        self.assertEqual(heads[0]['history_weighted_mean_lag'],1.)
        self.assertEqual(heads[1]['history_weighted_mean_lag'],5.)
        pooled=m.pool_rows(list(heads.values()),'full_heads')[0]
        self.assertEqual(pooled['head'],'all');self.assertEqual(pooled['active_queries'],12)
        self.assertEqual(pooled['history_weighted_mean_lag'],3.)
        self.assertEqual(pooled['pooled_head_count'],2)

    def test_replay_requires_original_predictions_and_class_f1(self):
        m=load();labels=[0,1,1];pred=[0,1,0];expected=m.metrics(labels,pred,2)
        proof=m.verify_replay(labels,pred,expected,dict(labels=labels,predictions=pred))
        self.assertTrue(proof['predictions_exact'])
        with self.assertRaises(m.ReplayMismatch):m.verify_replay(labels,[0,0,0],expected,dict(labels=labels,predictions=pred))
        expected['class_f1'][0]+=.001
        with self.assertRaises(m.ReplayMismatch):m.verify_replay(labels,pred,expected,dict(labels=labels,predictions=pred))


if __name__=='__main__':unittest.main()
