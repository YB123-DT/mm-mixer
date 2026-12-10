"""Early-only private FFN placement reuses the existing copied D-axis path."""
from pathlib import Path
import subprocess
import sys
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss

ROOT=Path(__file__).resolve().parents[1]


def config(dataset='iemocap',**overrides):
    values=dict(dim=16,heads=2,dropout=0.,attention_dropout=0.,modality_dropout=0.,
                auxiliary_context='projection',auxiliary_entropy=False,
                auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',
                temporal_upgrade=True,modality_mixing='static',dynamic_modality=False,
                fusion_mode='concat',classifier_head='linear')
    values.update(overrides)
    return MixerConfig(dataset,**values)


def batch(cfg):
    generator=torch.Generator().manual_seed(857)
    data={m:torch.randn(2,5,width,generator=generator) for m,width in cfg.input_dims.items()}
    data['umask']=torch.tensor([[True]*5,[True]*3+[False]*2])
    data['qmask']=F.one_hot(torch.arange(5).remainder(2).expand(2,-1),cfg.speakers).float()
    data['labels']=torch.arange(5).remainder(cfg.classes).expand(2,-1).clone()
    data['labels'][~data['umask']]=-100;data['v'][0,1].zero_()
    return data


class EarlyFFNTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(23)
        try:config(ffn_sharing='early')
        except ValueError:self.fail('early-only private FFN placement is missing')

    def test_all_four_previous_policies_preserve_state_rng_output_and_gradients(self):
        name='_early_reference_04bd8fb';legacy=types.ModuleType(name);sys.modules[name]=legacy
        try:
            source=subprocess.check_output(['git','show','04bd8fb:dialogue_mixer/model.py'],cwd=ROOT,text=True)
            exec(compile(source,'04bd8fb/model.py','exec'),legacy.__dict__)
            for mode in ('shared','modality','exit','adapter32'):
                for dataset in ('iemocap','meld'):
                    options=dict(dim=16,heads=2,dropout=.3,attention_dropout=.1,modality_dropout=.1,
                                 auxiliary_context='projection',ffn_sharing=mode)
                    torch.manual_seed(73);actual=DialogueMMMixer(MixerConfig(dataset,**options));rng=torch.get_rng_state()
                    torch.manual_seed(73);reference=legacy.DialogueMMMixer(legacy.MixerConfig(dataset,**options))
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    self.assertEqual(actual.state_dict().keys(),reference.state_dict().keys())
                    for key,tensor in actual.state_dict().items():self.assertTrue(torch.equal(tensor,reference.state_dict()[key]),key)
                    data=batch(actual.config)
                    for training in (False,True):
                        actual.train(training);reference.train(training);actual.zero_grad(set_to_none=True);reference.zero_grad(set_to_none=True)
                        torch.manual_seed(89);out=actual(data);rng=torch.get_rng_state();torch.manual_seed(89);expected=reference(data)
                        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                        for key,value in out.items():
                            if torch.is_tensor(value):torch.testing.assert_close(value,expected[key],rtol=0,atol=0,msg=key)
                            else:self.assertEqual(value,expected[key])
                        dialogue_loss(out,data['labels'])['loss'].backward();dialogue_loss(expected,data['labels'])['loss'].backward()
                        params=dict(reference.named_parameters())
                        for key,param in actual.named_parameters():
                            self.assertEqual(param.grad is None,params[key].grad is None,key)
                            if param.grad is not None:torch.testing.assert_close(param.grad,params[key].grad,rtol=0,atol=0,msg=key)
        finally:sys.modules.pop(name,None)

    def test_only_first_block_is_private_for_two_three_and_four_layers(self):
        for layers in (2,3,4):
            for temporal in ('shared','full'):
                torch.manual_seed(37);shared=DialogueMMMixer(config(layers=layers,temporal_sharing=temporal));rng=torch.get_rng_state()
                torch.manual_seed(37);early=DialogueMMMixer(config(layers=layers,temporal_sharing=temporal,ffn_sharing='early'))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual([b.ffn_sharing for b in early.blocks],['modality']+['shared']*(layers-1))
                for index,(base,block) in enumerate(zip(shared.blocks,early.blocks)):
                    if index==0:
                        self.assertIsInstance(block.norm,nn.ModuleList);self.assertIsInstance(block.ffn,nn.ModuleList)
                        for m in range(3):
                            for key,tensor in base.norm.state_dict().items():self.assertTrue(torch.equal(tensor,block.norm[m].state_dict()[key]))
                            for key,tensor in base.ffn.state_dict().items():self.assertTrue(torch.equal(tensor,block.ffn[m].state_dict()[key]))
                        for key in base.ffn.state_dict():self.assertEqual(len({f.state_dict()[key].data_ptr() for f in block.ffn}),3)
                    else:
                        self.assertIsInstance(block.norm,nn.LayerNorm);self.assertIsInstance(block.ffn,nn.Sequential)
                        for key,tensor in base.ffn.state_dict().items():self.assertTrue(torch.equal(tensor,block.ffn.state_dict()[key]))
                    for section in ('temporal','modality'):
                        for key,tensor in getattr(base,section).state_dict().items():self.assertTrue(torch.equal(tensor,getattr(block,section).state_dict()[key]))
                for key,tensor in shared.classifier.state_dict().items():self.assertTrue(torch.equal(tensor,early.classifier.state_dict()[key]))

    def test_cloned_initial_function_and_full_tensor_dropout_rng_are_preserved(self):
        for dataset in ('iemocap','meld'):
            for layers in (2,3,4):
                opts=dict(dim=256,heads=8,layers=layers,dropout=.3,attention_dropout=.1,modality_dropout=.1)
                torch.manual_seed(41);shared=DialogueMMMixer(config(dataset,**opts))
                torch.manual_seed(41);early=DialogueMMMixer(config(dataset,ffn_sharing='early',**opts))
                data=batch(shared.config)
                for training in (False,True):
                    shared.train(training);early.train(training)
                    torch.manual_seed(59);expected=shared(data);rng=torch.get_rng_state();torch.manual_seed(59);actual=early(data)
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    for key in ('logits','hidden','fused','routes'):
                        self.assertLessEqual((actual[key]-expected[key]).abs().max().item(),2e-6,key)
                        torch.testing.assert_close(actual[key],expected[key],rtol=1e-6,atol=2e-6,msg=key)

    def test_early_private_parameters_enter_optimizer_and_really_update(self):
        for dataset in ('iemocap','meld'):
            model=DialogueMMMixer(config(dataset,layers=3,ffn_sharing='early'))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=0.)
            registered={id(p) for g in optimizer.param_groups for p in g['params']}
            chosen={k:p for k,p in model.named_parameters() if k.startswith(('blocks.0.norm.','blocks.0.ffn.'))}
            self.assertEqual(len(chosen),18);self.assertTrue(all(id(p) in registered for p in chosen.values()))
            before={k:p.detach().clone() for k,p in chosen.items()};data=batch(model.config)
            dialogue_loss(model(data),data['labels'])['loss'].backward()
            for key,param in chosen.items():self.assertIsNotNone(param.grad,key);self.assertTrue(torch.isfinite(param.grad).all(),key)
            optimizer.step()
            for key,param in chosen.items():self.assertFalse(torch.equal(before[key],param),key)
            self.assertFalse(torch.equal(model.blocks[0].ffn[0][0].weight,model.blocks[0].ffn[1][0].weight))

    def test_padding_missing_and_causal_semantics_are_unchanged(self):
        for dataset in ('iemocap','meld'):
            for layers in (2,3,4):
                model=DialogueMMMixer(config(dataset,layers=layers,ffn_sharing='early')).eval();data=batch(model.config);out=model(data)
                self.assertTrue(torch.equal(out['hidden'][~out['physical_available']],torch.zeros_like(out['hidden'][~out['physical_available']])))
                changed={k:v.clone() for k,v in data.items()};changed['t'][:,3:,0].add_(6.)
                torch.testing.assert_close(out['logits'][:,:3],model(changed)['logits'][:,:3],rtol=0,atol=0)
                for modality in ('t','a','v'):data[modality].zero_()
                model.zero_grad(set_to_none=True);empty=model(data);loss=dialogue_loss(empty,data['labels'])['loss'];loss.backward()
                self.assertTrue(torch.isfinite(empty['logits']).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_early_and_exit_have_equal_capacity_and_expected_f1_linear_counts(self):
        for dataset,expected in (('iemocap',3660418),('meld',3330431)):
            for layers in (2,3,4):
                opts=dict(dim=256,heads=8,layers=layers)
                base=DialogueMMMixer(config(dataset,**opts));early=DialogueMMMixer(config(dataset,ffn_sharing='early',**opts));exit_model=DialogueMMMixer(config(dataset,ffn_sharing='exit',**opts))
                count=lambda m:sum(p.numel() for p in m.parameters())
                self.assertEqual(count(early),count(exit_model));self.assertEqual(count(early)-count(base),1052160)
                if layers==2:self.assertEqual(count(early),expected)
        with self.assertRaises(ValueError):config(ffn_sharing='middle')


if __name__=='__main__':unittest.main()
