"""Modality-private D-axis parameters retain shared initialization and dropout."""
from dataclasses import fields
from pathlib import Path
import subprocess
import sys
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.model import DialogueMixerBlock

ROOT=Path(__file__).resolve().parents[1]


def config(dataset='iemocap',**overrides):
    options=dict(dim=16,heads=2,dropout=0.,attention_dropout=0.,modality_dropout=0.,
                 auxiliary_context='projection',auxiliary_entropy=False,
                 auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',
                 temporal_upgrade=True,modality_mixing='static',dynamic_modality=False,
                 fusion_mode='concat',classifier_head='linear')
    options.update(overrides)
    return MixerConfig(dataset,**options)


def batch(cfg):
    generator=torch.Generator().manual_seed(831)
    result={m:torch.randn(2,5,width,generator=generator) for m,width in cfg.input_dims.items()}
    result['umask']=torch.tensor([[True]*5,[True]*3+[False]*2])
    result['qmask']=F.one_hot(torch.arange(5).remainder(2).expand(2,-1),cfg.speakers).float()
    result['labels']=torch.arange(5).remainder(cfg.classes).expand(2,-1).clone()
    result['labels'][~result['umask']]=-100
    result['v'][0,1].zero_()
    return result


class FFNSpecializationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(673)
        self.assertIn('ffn_sharing',{f.name for f in fields(MixerConfig)},
                      'modality-private FFN configuration is missing')

    def test_shared_path_preserves_frozen_structure_state_rng_outputs_and_gradients(self):
        name='_ffn_legacy_58ded2b';legacy=types.ModuleType(name);sys.modules[name]=legacy
        try:
            source=subprocess.check_output(['git','show','58ded2b:dialogue_mixer/model.py'],cwd=ROOT,text=True)
            exec(compile(source,'58ded2b/model.py','exec'),legacy.__dict__)
            for dataset in ('iemocap','meld'):
                opts=dict(dim=16,heads=2,dropout=.3,attention_dropout=.1,modality_dropout=.1,
                          auxiliary_context='projection')
                torch.manual_seed(89);actual=DialogueMMMixer(MixerConfig(dataset,**opts));rng=torch.get_rng_state()
                torch.manual_seed(89);reference=legacy.DialogueMMMixer(legacy.MixerConfig(dataset,**opts))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual(actual.state_dict().keys(),reference.state_dict().keys())
                for key,value in actual.state_dict().items():self.assertTrue(torch.equal(value,reference.state_dict()[key]),key)
                inputs=batch(actual.config)
                for training in (False,True):
                    actual.train(training);reference.train(training);actual.zero_grad(set_to_none=True);reference.zero_grad(set_to_none=True)
                    torch.manual_seed(61);out=actual(inputs);rng=torch.get_rng_state()
                    torch.manual_seed(61);expected=reference(inputs)
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    for key,value in out.items():
                        if torch.is_tensor(value):torch.testing.assert_close(value,expected[key],rtol=0,atol=0,msg=key)
                        else:self.assertEqual(value,expected[key])
                    dialogue_loss(out,inputs['labels'])['loss'].backward()
                    dialogue_loss(expected,inputs['labels'])['loss'].backward()
                    parameters=dict(reference.named_parameters())
                    for key,param in actual.named_parameters():
                        self.assertEqual(param.grad is None,parameters[key].grad is None,key)
                        if param.grad is not None:torch.testing.assert_close(param.grad,parameters[key].grad,rtol=0,atol=0,msg=key)
        finally:sys.modules.pop(name,None)

    def test_private_norms_and_ffns_are_independent_copies_without_extra_random_draws(self):
        for temporal in ('shared','full'):
            torch.manual_seed(432);shared=DialogueMMMixer(config(temporal_sharing=temporal));rng=torch.get_rng_state()
            torch.manual_seed(432);separate=DialogueMMMixer(config(temporal_sharing=temporal,ffn_sharing='modality'))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for base,block in zip(shared.blocks,separate.blocks):
                self.assertIsInstance(block.norm,nn.ModuleList);self.assertIsInstance(block.ffn,nn.ModuleList)
                self.assertEqual(len(block.norm),3);self.assertEqual(len(block.ffn),3)
                for modality in range(3):
                    for key,tensor in block.norm[modality].state_dict().items():self.assertTrue(torch.equal(tensor,base.norm.state_dict()[key]))
                    for key,tensor in block.ffn[modality].state_dict().items():self.assertTrue(torch.equal(tensor,base.ffn.state_dict()[key]))
                for key in base.ffn.state_dict():self.assertEqual(len({f.state_dict()[key].data_ptr() for f in block.ffn}),3)
                for key in base.norm.state_dict():self.assertEqual(len({f.state_dict()[key].data_ptr() for f in block.norm}),3)
            for section in ('projections','classifier'):
                for key,tensor in getattr(shared,section).state_dict().items():self.assertTrue(torch.equal(tensor,getattr(separate,section).state_dict()[key]),key)
            for base,block in zip(shared.blocks,separate.blocks):
                for section in ('temporal','modality'):
                    for key,tensor in getattr(base,section).state_dict().items():self.assertTrue(torch.equal(tensor,getattr(block,section).state_dict()[key]),key)

    def test_copied_initial_functions_and_dropout_rng_match_in_train_and_eval(self):
        for dataset in ('iemocap','meld'):
            for width,heads in ((16,2),(256,8)):
                for temporal in ('shared','full'):
                    opts=dict(dim=width,heads=heads,dropout=.35,attention_dropout=.2,modality_dropout=.1,temporal_sharing=temporal)
                    torch.manual_seed(13);shared=DialogueMMMixer(config(dataset,**opts))
                    torch.manual_seed(13);separate=DialogueMMMixer(config(dataset,ffn_sharing='modality',**opts))
                    inputs=batch(shared.config)
                    for training in (False,True):
                        with self.subTest(dataset=dataset,width=width,temporal=temporal,training=training):
                            shared.train(training);separate.train(training)
                            torch.manual_seed(17);reference=shared(inputs);rng=torch.get_rng_state()
                            torch.manual_seed(17);actual=separate(inputs)
                            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                            for key in ('logits','hidden','fused','routes'):
                                # Independent GEMMs can round differently at D256;
                                # parameter copies, dropout layout and RNG are exact.
                                if width == 16:
                                    torch.testing.assert_close(actual[key],reference[key],rtol=0,atol=0,msg=key)
                                else:
                                    self.assertLessEqual((actual[key]-reference[key]).abs().max().item(),2e-6,key)
                                    torch.testing.assert_close(actual[key],reference[key],rtol=1e-6,atol=2e-6,msg=key)

    def test_private_update_only_changes_the_selected_modality(self):
        block=DialogueMixerBlock(config(ffn_sharing='modality'))
        value=torch.randn(2,5,3,16)
        before=block._feature_update(value)
        with torch.no_grad():block.ffn[1][0].bias.add_(2.)
        after=block._feature_update(value)
        torch.testing.assert_close(after[:,:,(0,2)],before[:,:,(0,2)],rtol=0,atol=0)
        self.assertGreater((after[:,:,1]-before[:,:,1]).abs().max().item(),1e-6)

    def test_all_private_parameters_receive_finite_gradients_and_real_updates(self):
        for dataset in ('iemocap','meld'):
            block=DialogueMixerBlock(config(dataset,ffn_sharing='modality'))
            value=torch.randn(2,5,3,16);target=torch.randn_like(value)
            before={n:p.detach().clone() for n,p in block.named_parameters() if n.startswith(('norm.','ffn.'))}
            opt=torch.optim.AdamW(block.parameters(),lr=.01,weight_decay=0.)
            (block._feature_update(value)-target).square().mean().backward()
            params=dict(block.named_parameters())
            for name in before:
                self.assertIsNotNone(params[name].grad,name);self.assertTrue(torch.isfinite(params[name].grad).all(),name)
            opt.step()
            for name,tensor in before.items():self.assertFalse(torch.equal(tensor,params[name]),name)
            self.assertFalse(torch.equal(block.ffn[0][0].weight,block.ffn[1][0].weight))

    def test_mask_dropout_and_causality_are_preserved(self):
        for dataset in ('iemocap','meld'):
            for temporal in ('shared','full'):
                model=DialogueMMMixer(config(dataset,temporal_sharing=temporal,ffn_sharing='modality')).eval()
                inputs=batch(model.config);out=model(inputs)
                self.assertTrue(torch.equal(out['hidden'][~out['physical_available']],torch.zeros_like(out['hidden'][~out['physical_available']])))
                changed={k:v.clone() for k,v in inputs.items()};changed['t'][:,3:,0].add_(4.)
                torch.testing.assert_close(out['logits'][:,:3],model(changed)['logits'][:,:3],rtol=0,atol=0)
                for modality in ('t','a','v'):inputs[modality].zero_()
                model.zero_grad(set_to_none=True);empty=model(inputs);loss=dialogue_loss(empty,inputs['labels'])['loss'];loss.backward()
                self.assertTrue(torch.isfinite(empty['logits']).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_actual_f1_linear_parameter_counts_include_private_pre_norm(self):
        expected={'iemocap':(4712578,6028422),'meld':(4382591,5698435)}
        for dataset in ('iemocap','meld'):
            base=DialogueMMMixer(config(dataset,dim=256,heads=8))
            only=DialogueMMMixer(config(dataset,dim=256,heads=8,ffn_sharing='modality'))
            both=DialogueMMMixer(config(dataset,dim=256,heads=8,temporal_sharing='full',ffn_sharing='modality'))
            base_n=sum(p.numel() for p in base.parameters());only_n=sum(p.numel() for p in only.parameters());both_n=sum(p.numel() for p in both.parameters())
            self.assertEqual(only_n-base_n,2104320)
            self.assertEqual((only_n,both_n),expected[dataset])
        with self.assertRaises(ValueError):config(ffn_sharing='invalid')


if __name__=='__main__':unittest.main()
