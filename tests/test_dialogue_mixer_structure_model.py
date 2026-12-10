"""Behavioral contracts for optional relation-specific L and grouped M upgrades."""
from dataclasses import fields
from pathlib import Path
import math
import subprocess
import sys
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.model import SpeakerTemporalMixing, DynamicModalityMixing

ROOT = Path(__file__).resolve().parents[1]


def cfg(dataset='iemocap', **kwargs):
    values = dict(dim=16, heads=2, dropout=0., attention_dropout=0., modality_dropout=0.,
                  auxiliary_context='projection')
    values.update(kwargs)
    return MixerConfig(dataset, **values)


def batch(config):
    result = {m: torch.randn(2, 6, width) for m, width in config.input_dims.items()}
    result['umask'] = torch.tensor([[True]*6, [True]*4+[False]*2])
    result['qmask'] = F.one_hot(torch.arange(6).remainder(2).expand(2,-1), config.speakers).float()
    result['labels'] = torch.arange(6).remainder(config.classes).expand(2,-1).clone()
    result['labels'][~result['umask']] = -100
    result['v'][0,1].zero_()
    return result


class StructureModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(71)
        self.assertTrue({'temporal_upgrade','route_groups','modality_embedding'} <=
                        {f.name for f in fields(MixerConfig)}, 'structure upgrade controls are missing')

    def test_default_is_exact_historical_model_including_gradients(self):
        name = '_structure_historical_model'
        old = types.ModuleType(name);sys.modules[name] = old
        try:
            source = subprocess.check_output(['git','show','227849b:dialogue_mixer/model.py'],cwd=ROOT,text=True)
            exec(compile(source,'227849b/model.py','exec'),old.__dict__)
            for dataset in ('iemocap','meld'):
                options = dict(dim=16,heads=2,dropout=.3,attention_dropout=.2,
                               modality_dropout=.2,auxiliary_context='projection')
                torch.manual_seed(83);actual=DialogueMMMixer(MixerConfig(dataset,**options));rng=torch.get_rng_state()
                torch.manual_seed(83);expected=old.DialogueMMMixer(old.MixerConfig(dataset,**options))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual(actual.state_dict().keys(),expected.state_dict().keys())
                for key,value in actual.state_dict().items():self.assertTrue(torch.equal(value,expected.state_dict()[key]))
                inputs=batch(actual.config)
                for training in (False,True):
                    actual.train(training);expected.train(training)
                    actual.zero_grad(set_to_none=True);expected.zero_grad(set_to_none=True)
                    torch.manual_seed(97);out=actual(inputs);rng=torch.get_rng_state()
                    torch.manual_seed(97);ref=expected(inputs)
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    self.assertEqual(out.keys(),ref.keys())
                    for key in out:
                        if torch.is_tensor(out[key]):self.assertTrue(torch.equal(out[key],ref[key]),key)
                        else:self.assertEqual(out[key],ref[key])
                    dialogue_loss(out,inputs['labels'])['loss'].backward()
                    dialogue_loss(ref,inputs['labels'])['loss'].backward()
                    for (key,param),(_,reference) in zip(actual.named_parameters(),expected.named_parameters()):
                        self.assertEqual(param.grad is None,reference.grad is None,key)
                        if param.grad is not None:self.assertTrue(torch.equal(param.grad,reference.grad),key)
        finally:sys.modules.pop(name,None)

    def test_l_upgrade_has_independent_relation_outputs_and_multiscale_decays(self):
        layer=SpeakerTemporalMixing(cfg(dim=256,heads=8,temporal_upgrade=True))
        self.assertEqual(tuple(layer.raw_decay.shape),(3,2,8))
        positive=F.softplus(layer.raw_decay)
        expected=torch.logspace(math.log10(.005),math.log10(.5),8)
        torch.testing.assert_close(positive,expected.expand(3,2,8))
        self.assertIsNot(layer.output_intra.weight,layer.output_inter.weight)
        self.assertTrue(torch.equal(layer.output_intra.weight,layer.output_inter.weight))
        self.assertFalse(hasattr(layer,'output'))

    def test_l_shared_values_recover_original_function_and_decay_maps_to_modality_head(self):
        base=SpeakerTemporalMixing(cfg(dim=8,heads=8))
        new=SpeakerTemporalMixing(cfg(dim=8,heads=8,temporal_upgrade=True))
        with torch.no_grad():
            new.norm.load_state_dict(base.norm.state_dict());new.qkv.load_state_dict(base.qkv.state_dict())
            new.gate.load_state_dict(base.gate.state_dict())
            new.output_intra.load_state_dict(base.output.state_dict());new.output_inter.load_state_dict(base.output.state_dict())
            new.raw_decay.fill_(math.log(math.expm1(.05)))
        value=torch.randn(2,6,3,8);available=torch.ones(2,6,3,dtype=torch.bool)
        speakers=F.one_hot(torch.arange(6).remainder(2).expand(2,-1),2).float()
        torch.testing.assert_close(base(value,available,speakers),new(value,available,speakers),rtol=0,atol=0)
        # With identity outputs and one-dimensional heads, perturb one selected head only.
        new.norm=nn.Identity()
        with torch.no_grad():
            new.qkv.weight.zero_();new.qkv.weight[16:]=torch.eye(8)
            new.output_intra.weight.copy_(torch.eye(8));new.output_inter.weight.copy_(torch.eye(8))
        speakers=F.one_hot(torch.zeros(2,6,dtype=torch.long),2).float()
        value=torch.arange(2*6*3*8,dtype=torch.float32).reshape(2,6,3,8)/10
        before=new(value,available,speakers)
        with torch.no_grad():new.raw_decay[1,0,3].add_(2)
        after=new(value,available,speakers)
        changed=(after-before).abs().sum((0,1))>1e-7
        expected=torch.zeros(3,8,dtype=torch.bool);expected[1,3]=True
        self.assertTrue(torch.equal(changed,expected))

    def test_group_routes_mix_only_their_corresponding_channels(self):
        layer=DynamicModalityMixing(cfg(dim=8,heads=2,route_groups=4,
                                       auxiliary_entropy=False))
        layer.norm=nn.Identity()
        with torch.no_grad():
            layer.value.weight.copy_(torch.eye(8))
            for p in layer.router.parameters():p.zero_()
            scores=torch.full((4,3,3),-80.)
            for group,source in enumerate((0,1,2,0)):scores[group,:,source]=80.
            layer.router[-1].bias.copy_(scores.flatten())
        value=torch.arange(24,dtype=torch.float32).reshape(1,1,3,8)
        available=torch.ones(1,1,3,dtype=torch.bool)
        actual,routes=layer(value,available,None)
        self.assertEqual(tuple(routes.shape),(1,1,4,3,3))
        expected=value.clone()
        for group,source in enumerate((0,1,2,0)):
            expected[...,2*group:2*group+2]+=value[:,:,source:source+1,2*group:2*group+2]
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(routes.sum(-1),torch.ones_like(routes.sum(-1)))
        available[...,2]=False
        actual,routes=layer(value*available[...,None],available,None)
        self.assertTrue(torch.equal(routes[...,2,:],torch.zeros_like(routes[...,2,:])))
        self.assertTrue(torch.equal(routes[...,:,2],torch.zeros_like(routes[...,:,2])))
        self.assertTrue(torch.equal(actual[:,:,2],torch.zeros_like(actual[:,:,2])))

    def test_one_global_embedding_router_only_keeps_auxiliary_inputs_unchanged(self):
        config=cfg(route_groups=4,modality_embedding='router')
        model=DialogueMMMixer(config).eval();inputs=batch(config)
        self.assertEqual(tuple(model.modality_embed.shape),(1,1,3,16))
        self.assertEqual([n for n,_ in model.named_parameters() if 'modality_embed' in n],['modality_embed'])
        before=model(inputs)
        with torch.no_grad():model.modality_embed.copy_(torch.randn_like(model.modality_embed))
        after=model(inputs)
        self.assertTrue(torch.equal(before['aux_logits'],after['aux_logits']))
        self.assertFalse(torch.equal(before['routes'],after['routes']))
        self.assertTrue(torch.equal(after['hidden'][0,1,2],torch.zeros(16)))
        # Zero-valued input remains physically missing even with nonzero embedding.
        for m in ('t','a','v'):inputs[m][0,2].zero_()
        after=model(inputs)
        self.assertFalse(after['physical_available'][0,2].any())
        self.assertTrue(torch.equal(after['hidden'][0,2],torch.zeros(3,16)))

    def test_input_embedding_alters_projection_auxiliary_features_but_respects_missing_mask(self):
        model=DialogueMMMixer(cfg(route_groups=4,modality_embedding='input')).eval();inputs=batch(model.config)
        before=model(inputs)
        with torch.no_grad():model.modality_embed.fill_(.4)
        after=model(inputs)
        self.assertFalse(torch.equal(before['aux_logits'],after['aux_logits']))
        self.assertTrue(torch.equal(after['auxiliary_hidden'][0,1,2],torch.zeros(16)))

    def test_upgrades_have_finite_updated_parameters_causality_and_masking(self):
        for dataset in ('iemocap','meld'):
            for settings in ({'temporal_upgrade':True},{'route_groups':4,'modality_embedding':'router'},
                             {'route_groups':4,'modality_embedding':'input'}):
                with self.subTest(dataset=dataset,settings=settings):
                    model=DialogueMMMixer(cfg(dataset,**settings));inputs=batch(model.config)
                    initial={name:p.detach().clone() for name,p in model.named_parameters()}
                    loss=dialogue_loss(model(inputs),inputs['labels'])['loss'];self.assertTrue(torch.isfinite(loss))
                    loss.backward();opt=torch.optim.AdamW(model.parameters(),lr=.01);opt.step()
                    for name,p in model.named_parameters():
                        if any(x in name for x in ('raw_decay','output_intra','output_inter','modality_embed')):
                            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
                            self.assertFalse(torch.equal(initial[name],p),name)
                    model.eval();before=model(inputs)
                    changed={k:v.clone() for k,v in inputs.items()}
                    for m in ('t','a','v'):changed[m][:,4:]+=10
                    after=model(changed)
                    torch.testing.assert_close(before['logits'][:,:4],after['logits'][:,:4],rtol=0,atol=0)
                    self.assertTrue(torch.equal(before['hidden'][1,4:],torch.zeros_like(before['hidden'][1,4:])))

    def test_invalid_structural_combinations_fail_before_running(self):
        for overrides in ({'route_groups':3},{'route_groups':True},{'route_groups':4,'dim':10},
                          {'modality_embedding':'unknown'},{'temporal_upgrade':True,'speaker_decoupling':False},
                          {'temporal_upgrade':True,'temporal_axis':False},
                          {'modality_embedding':'router','dynamic_modality':False}):
            with self.subTest(overrides=overrides),self.assertRaises(ValueError):cfg(**overrides)


if __name__=='__main__':unittest.main()
