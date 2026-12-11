import dataclasses
import sys
import unittest
from unittest.mock import patch

import torch
from dialogue_mixer.model import DialogueMMMixer, MixerConfig
from dialogue_mixer import train


class SoftmaxMAxisTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def model(self, mode, dataset='meld', dim=8):
        torch.manual_seed(13)
        return DialogueMMMixer(MixerConfig(
            dataset, dim=dim, heads=2 if dim==8 else 8,
            temporal_upgrade=True, dropout=.4, modality_dropout=0,
            fusion_mode='concat', classifier_head='linear',
            modality_mixing='static', dynamic_modality=False,
            auxiliary_supervision=False, auxiliary_entropy=False,
            router_entropy='none', fusion_entropy='none',
            m_axis_variant=mode))

    def test_same_parameters_initialization_and_rng_as_full(self):
        for ds, count in [('iemocap',2608258),('meld',2278271)]:
            base=self.model('full',ds,256);rng=torch.get_rng_state()
            model=self.model('softmax',ds,256)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters()),count)
            self.assertEqual(set(base.state_dict()),set(model.state_dict()))
            for name,p in base.state_dict().items():
                self.assertTrue(torch.equal(p,model.state_dict()[name]),name)

    def test_masked_row_softmax_formula_and_empty_rows(self):
        model=self.model('softmax').eval();m=model.blocks[0].modality
        x=torch.randn(2,4,3,8,requires_grad=True)
        mask=torch.ones(2,4,3,dtype=torch.bool);mask[0,1,2]=False;mask[1,3]=False
        y,route=m(x,mask,None)
        allowed=mask[...,None]&mask[...,None,:]
        logits=m.mixer.weight.expand(2,4,3,3)
        expected=torch.softmax(logits.masked_fill(~allowed,torch.finfo(x.dtype).min),-1)*allowed
        torch.testing.assert_close(route,expected,atol=0,rtol=0)
        self.assertTrue((route>=0).all())
        torch.testing.assert_close(route.sum(-1),mask.to(x.dtype))
        expected_y=(x+route@m.value(m.norm(x)*mask[...,None]))*mask[...,None]
        torch.testing.assert_close(y,expected_y,atol=0,rtol=0)
        changed=x.detach().clone();changed[~mask]=10000
        torch.testing.assert_close(m(changed,mask,None)[0],y)
        y.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(m.mixer.weight.grad).all())
        self.assertGreater(m.mixer.weight.grad.abs().sum().item(),0)
        old=m.mixer.weight.detach().clone()
        torch.optim.SGD(m.parameters(),lr=.01).step()
        self.assertFalse(torch.equal(old,m.mixer.weight))

    def test_cli_and_all_missing_backward(self):
        argv=['mm','train','--dataset','meld','--pickle','unused','--output','unused',
              '--modality-mixing','static','--m-axis-variant','softmax']
        with patch.object(sys,'argv',argv),patch.object(train,'run_training') as run:
            train.main()
        self.assertEqual(run.call_args.args[1].m_axis_variant,'softmax')
        model=self.model('softmax')
        for block in model.blocks:
            x=torch.randn(2,4,3,8,requires_grad=True);mask=torch.zeros(2,4,3,dtype=torch.bool)
            y,r=block.modality(x,mask,None)
            self.assertTrue(torch.equal(y,torch.zeros_like(y)))
            self.assertTrue(torch.equal(r,torch.zeros_like(r)))
            y.sum().backward();self.assertTrue(torch.isfinite(x.grad).all())

if __name__=='__main__':
    unittest.main()

class SoftmaxQueueTests(unittest.TestCase):
    def test_six_jobs_and_exact_m4_recipes(self):
        import json,importlib.util
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        s=importlib.util.spec_from_file_location('m5_queue',root/'experiments/dialogue_css_m_axis_controls_20261211/run_grid.py')
        q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
        p=json.loads((root/'experiments/dialogue_css_m_axis_softmax_20261211/plan.json').read_text())
        refs=json.loads((root/'experiments/dialogue_css_m_axis_softmax_20261211/m4_reference.json').read_text())
        jobs=q.make_jobs(p)
        self.assertEqual(len(jobs),6);self.assertEqual(sum(j['epochs'] for j in jobs),450)
        self.assertNotIn(4,q.HEALTHY)
        for j in jobs:
            self.assertEqual(j['variant'],'M5');self.assertEqual(j['m_axis_variant'],'softmax')
            self.assertEqual(q.parameter_delta(j),0)
            ref=next(r for r in refs if r['dataset']==j['dataset'] and r['seed']==j['seed'])
            for k in ['lr','dropout','modality_dropout','epochs','batch_size']:
                self.assertEqual(j[k],ref[k])
