"""Fusion identity preservation, signed group routing and physical-mask semantics."""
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
from dialogue_mixer.model import StaticModalityMixing

ROOT = Path(__file__).resolve().parents[1]
NEW_FIELDS = ('fusion_mode', 'classifier_head', 'static_groups', 'temporal_sharing')


def config(dataset='iemocap', **changes):
    options = dict(dim=16, heads=2, dropout=0., attention_dropout=0., modality_dropout=0.,
                   auxiliary_context='projection', auxiliary_entropy=False,
                   auxiliary_supervision=False, router_entropy='none', fusion_entropy='none',
                   temporal_upgrade=True, modality_mixing='static')
    options.update(changes)
    return MixerConfig(dataset, **options)


def batch(cfg):
    result = {m: torch.randn(2, 5, width) for m, width in cfg.input_dims.items()}
    result['umask'] = torch.tensor([[True]*5, [True]*3+[False]*2])
    result['qmask'] = F.one_hot(torch.arange(5).remainder(2).expand(2,-1), cfg.speakers).float()
    result['labels'] = torch.arange(5).remainder(cfg.classes).expand(2,-1).clone()
    result['labels'][~result['umask']] = -100
    result['v'][0, 1].zero_()
    return result


class FusionGroupModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(910)
        for name in NEW_FIELDS:
            self.assertIn(name, {f.name for f in fields(MixerConfig)},
                          f'independent fusion/group configuration {name} is missing')

    def test_default_matches_old_initialization_outputs_rng_and_gradients(self):
        name = '_fusion_group_legacy'
        legacy = types.ModuleType(name);sys.modules[name] = legacy
        try:
            source = subprocess.check_output(['git','show','07d46de:dialogue_mixer/model.py'],cwd=ROOT,text=True)
            exec(compile(source,'07d46de/model.py','exec'),legacy.__dict__)
            for dataset in ('iemocap','meld'):
                opts=dict(dim=16,heads=2,dropout=.2,attention_dropout=.1,modality_dropout=.1,
                          auxiliary_context='projection')
                torch.manual_seed(87);model=DialogueMMMixer(MixerConfig(dataset,**opts));rng=torch.get_rng_state()
                torch.manual_seed(87);old=legacy.DialogueMMMixer(legacy.MixerConfig(dataset,**opts))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual(model.state_dict().keys(),old.state_dict().keys())
                for key,value in model.state_dict().items():self.assertTrue(torch.equal(value,old.state_dict()[key]),key)
                inputs=batch(model.config)
                for training in (False,True):
                    model.train(training);old.train(training);model.zero_grad(set_to_none=True);old.zero_grad(set_to_none=True)
                    torch.manual_seed(98);out=model(inputs);rng=torch.get_rng_state()
                    torch.manual_seed(98);reference=old(inputs)
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    self.assertEqual(out.keys(),reference.keys())
                    for key in out:
                        if torch.is_tensor(out[key]):self.assertTrue(torch.equal(out[key],reference[key]),key)
                        else:self.assertEqual(out[key],reference[key])
                    dialogue_loss(out,inputs['labels'])['loss'].backward()
                    dialogue_loss(reference,inputs['labels'])['loss'].backward()
                    for (key,value),(_,expected) in zip(model.named_parameters(),old.named_parameters()):
                        self.assertEqual(value.grad is None,expected.grad is None,key)
                        if value.grad is not None:self.assertTrue(torch.equal(value.grad,expected.grad),key)
        finally:sys.modules.pop(name,None)

    def test_four_fusion_modes_have_correct_features_heads_and_gradients(self):
        for dataset in ('iemocap','meld'):
            for fusion,head in (('weighted_sum','linear'),('concat','mlp'),
                                ('weighted_concat','mlp'),('concat','linear')):
                with self.subTest(dataset=dataset,fusion=fusion,head=head):
                    cfg=config(dataset,fusion_mode=fusion,classifier_head=head)
                    model=DialogueMMMixer(cfg);inputs=batch(cfg);out=model(inputs)
                    width=cfg.dim if fusion=='weighted_sum' else 3*cfg.dim
                    self.assertEqual(out['fused'].shape,(2,5,width))
                    if fusion=='concat':
                        self.assertIsNone(out['weights']);self.assertFalse(hasattr(model,'aggregate_score'))
                        reference=out['hidden'].flatten(-2)
                    elif fusion=='weighted_concat':
                        reference=(out['weights'].unsqueeze(-1)*out['hidden']).flatten(-2)
                    else:reference=(out['weights'].unsqueeze(-1)*out['hidden']).sum(2)
                    torch.testing.assert_close(out['fused'],reference,rtol=0,atol=0)
                    if head=='linear':self.assertEqual(model.classifier.in_features,width)
                    else:self.assertEqual(model.classifier[0].in_features,width)
                    loss=dialogue_loss(out,inputs['labels'])['loss'];loss.backward()
                    for name,parameter in model.named_parameters():
                        self.assertIsNotNone(parameter.grad,name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(),name)

    def test_concat_mlp_remasks_missing_blocks_after_affine_layer_norm(self):
        for fusion in ('concat','weighted_concat'):
            cfg=config(fusion_mode=fusion,classifier_head='mlp')
            model=DialogueMMMixer(cfg);inputs=batch(cfg);inputs['v'].zero_()
            with torch.no_grad():model.classifier_norm.bias.fill_(4.)
            captured=[]
            hook=model.classifier[0].register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
            out=model(inputs);hook.remove();available=out['dropped_available']
            block_mask=available.unsqueeze(-1).expand(-1,-1,-1,cfg.dim).flatten(-2)
            self.assertTrue(torch.equal(captured[0][~block_mask],torch.zeros_like(captured[0][~block_mask])))
            self.assertTrue((captured[0][block_mask]!=0).any())

    def test_original_physical_mask_survives_normalized_zero_vectors(self):
        cfg=config();inputs=batch(cfg)
        for modality in ('t','a','v'):inputs[modality].zero_()
        original=inputs['umask'].unsqueeze(-1).expand(-1,-1,3).clone()
        inputs['physical_available']=original
        out=DialogueMMMixer(cfg)(inputs)
        self.assertTrue(torch.equal(out['physical_available'],original))
        self.assertTrue(torch.equal(out['dropped_available'],original))
        for invalid in (torch.ones(2,5,2,dtype=torch.bool),torch.full((2,5,3),2.),
                        torch.ones(2,5,3,dtype=torch.bool)):
            with self.subTest(shape=invalid.shape),self.assertRaises(ValueError):
                DialogueMMMixer(cfg)(dict(inputs,physical_available=invalid))

    def test_static_groups_clone_shared_initialization_without_rng_shift(self):
        for groups in (16,256):
            cfg=config(dim=256,heads=8)
            torch.manual_seed(64);shared=StaticModalityMixing(cfg);rng=torch.get_rng_state()
            torch.manual_seed(64);grouped=StaticModalityMixing(config(dim=256,heads=8,static_groups=groups))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertFalse(hasattr(grouped,'mixer'))
            self.assertEqual(grouped.group_weights.shape,(groups,3,3))
            for g in range(groups):torch.testing.assert_close(grouped.group_weights[g],shared.mixer.weight,rtol=0,atol=0)
            torch.testing.assert_close(grouped.value.weight,shared.value.weight,rtol=0,atol=0)
            self.assertEqual(sum(p.numel() for p in grouped.parameters())-sum(p.numel() for p in shared.parameters()),9*(groups-1))
            value=torch.randn(2,4,3,256);available=torch.ones(2,4,3,dtype=torch.bool);available[0,1,2]=False
            reference,_=shared(value,available,None);actual,routes=grouped(value,available,None)
            torch.testing.assert_close(actual,reference,rtol=0,atol=0)
            self.assertEqual(routes.shape,(2,4,groups,3,3))

    def test_grouped_full_models_start_exactly_equal_with_dropout_and_common_gradients(self):
        for groups in (16,256):
            settings=dict(dim=256,heads=8,dropout=.2,attention_dropout=.1,modality_dropout=.1)
            torch.manual_seed(64);shared=DialogueMMMixer(config(**settings));rng=torch.get_rng_state()
            torch.manual_seed(64);grouped=DialogueMMMixer(config(static_groups=groups,**settings))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            inputs=batch(shared.config)
            for training in (False,True):
                shared.train(training);grouped.train(training)
                shared.zero_grad(set_to_none=True);grouped.zero_grad(set_to_none=True)
                torch.manual_seed(59);reference=shared(inputs);rng=torch.get_rng_state()
                torch.manual_seed(59);actual=grouped(inputs)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                for key in ('logits','hidden','fused','weights'):
                    torch.testing.assert_close(actual[key],reference[key],rtol=0,atol=0)
                dialogue_loss(reference,inputs['labels'])['loss'].backward()
                dialogue_loss(actual,inputs['labels'])['loss'].backward()
                grouped_parameters=dict(grouped.named_parameters())
                for name,parameter in shared.named_parameters():
                    if '.mixer.weight' in name:continue
                    torch.testing.assert_close(grouped_parameters[name].grad,parameter.grad,rtol=0,atol=0,msg=name)
                for block in grouped.blocks:
                    self.assertIsNotNone(block.modality.group_weights.grad)
                    self.assertTrue(torch.isfinite(block.modality.group_weights.grad).all())
                    self.assertFalse(torch.equal(block.modality.group_weights.grad[0],block.modality.group_weights.grad[1]))

    def test_static_group_routing_uses_matching_value_channels_signed_weights_and_masks(self):
        cfg=config(dim=32,heads=2,static_groups=16)
        layer=StaticModalityMixing(cfg).double();layer.norm=nn.Identity()
        with torch.no_grad():
            layer.value.weight.copy_(torch.eye(32));layer.group_weights.zero_()
            for group in range(16):
                for target in range(3):layer.group_weights[group,target,(target+group)%3]=(-1.)**group*(group+1)/10
        value=torch.arange(3*32,dtype=torch.float64).reshape(1,1,3,32)
        available=torch.ones(1,1,3,dtype=torch.bool)
        actual,route=layer(value,available,None);expected=value.clone()
        for g in range(16):
            for target in range(3):expected[:,:,target,2*g:2*g+2]+=layer.group_weights[g,target,(target+g)%3]*value[:,:,(target+g)%3,2*g:2*g+2]
        torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
        self.assertTrue((route<0).any())
        available[:,:,2]=False
        output,route=layer(value,available,None)
        self.assertTrue(torch.equal(output[:,:,2],torch.zeros_like(output[:,:,2])))
        self.assertTrue(torch.equal(route[:,:,:,2,:],torch.zeros_like(route[:,:,:,2,:])))
        self.assertTrue(torch.equal(route[:,:,:,:,2],torch.zeros_like(route[:,:,:,:,2])))
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(layer.group_weights.grad).all())
        self.assertFalse(torch.equal(layer.group_weights.grad[0],layer.group_weights.grad[1]))

    def test_all_missing_fusion_forward_and_backward_remain_finite(self):
        for fusion,head in (('weighted_sum','linear'),('concat','linear'),('concat','mlp'),('weighted_concat','mlp')):
            cfg=config(fusion_mode=fusion,classifier_head=head,static_groups=16)
            model=DialogueMMMixer(cfg);inputs=batch(cfg)
            for modality in ('t','a','v'):inputs[modality].zero_()
            output=model(inputs);loss=dialogue_loss(output,inputs['labels'])['loss'];loss.backward()
            self.assertTrue(torch.isfinite(output['logits']).all())
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_invalid_fusion_group_and_temporal_specs_are_rejected(self):
        for changes in ({'fusion_mode':'bad'},{'classifier_head':'bad'},{'static_groups':4},
                        {'static_groups':16,'dim':24,'heads':2},{'static_groups':16,'modality_mixing':'tiny'},
                        {'temporal_sharing':'bad'},{'temporal_sharing':'qkv','temporal_upgrade':False}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):config(**changes)


if __name__=='__main__':unittest.main()
