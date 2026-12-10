"""Clean static/TinyNet/no-M controls preserve their intended comparison."""
from dataclasses import fields
import math
from pathlib import Path
import subprocess
import sys
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
import dialogue_mixer.model as model_module


ROOT = Path(__file__).resolve().parents[1]


def config(dataset='iemocap', **overrides):
    values = dict(dim=16, heads=2, dropout=0., attention_dropout=0., modality_dropout=0.,
                  auxiliary_context='projection', auxiliary_entropy=False,
                  auxiliary_supervision=False, router_entropy='none', fusion_entropy='none')
    values.update(overrides)
    return MixerConfig(dataset, **values)


def batch(cfg):
    result = {m: torch.randn(2, 6, width) for m, width in cfg.input_dims.items()}
    result['umask'] = torch.tensor([[True]*6, [True]*4+[False]*2])
    result['qmask'] = F.one_hot(torch.arange(6).remainder(2).expand(2, -1), cfg.speakers).float()
    result['labels'] = torch.arange(6).remainder(cfg.classes).expand(2, -1).clone()
    result['labels'][~result['umask']] = -100
    result['v'][0, 1].zero_()
    return result


class CleanModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(147)
        self.assertIn('modality_mixing', {f.name for f in fields(MixerConfig)},
                      'independent clean modality-mixing mode is missing')

    def test_legacy_default_preserves_initialization_rng_outputs_and_gradients(self):
        name = '_clean_legacy_model'
        legacy = types.ModuleType(name); sys.modules[name] = legacy
        try:
            source = subprocess.check_output(['git', 'show', 'c24b136:dialogue_mixer/model.py'],
                                             cwd=ROOT, text=True)
            exec(compile(source, 'c24b136/model.py', 'exec'), legacy.__dict__)
            for dataset in ('iemocap', 'meld'):
                settings = dict(dim=16, heads=2, dropout=.2, attention_dropout=.1,
                                modality_dropout=.1, auxiliary_context='projection')
                torch.manual_seed(21)
                actual = DialogueMMMixer(MixerConfig(dataset, **settings)); rng = torch.get_rng_state()
                torch.manual_seed(21)
                expected = legacy.DialogueMMMixer(legacy.MixerConfig(dataset, **settings))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(actual.state_dict().keys(), expected.state_dict().keys())
                for key, value in actual.state_dict().items():
                    self.assertTrue(torch.equal(value, expected.state_dict()[key]), key)
                inputs = batch(actual.config)
                for training in (False, True):
                    actual.train(training); expected.train(training)
                    actual.zero_grad(set_to_none=True); expected.zero_grad(set_to_none=True)
                    torch.manual_seed(33); out = actual(inputs); rng = torch.get_rng_state()
                    torch.manual_seed(33); ref = expected(inputs)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(out.keys(), ref.keys())
                    for key in out:
                        if torch.is_tensor(out[key]): self.assertTrue(torch.equal(out[key], ref[key]), key)
                        else: self.assertEqual(out[key], ref[key])
                    dialogue_loss(out, inputs['labels'])['loss'].backward()
                    dialogue_loss(ref, inputs['labels'])['loss'].backward()
                    for (key, parameter), (_, other) in zip(actual.named_parameters(), expected.named_parameters()):
                        self.assertEqual(parameter.grad is None, other.grad is None, key)
                        if parameter.grad is not None:
                            self.assertTrue(torch.equal(parameter.grad, other.grad), key)
        finally:
            sys.modules.pop(name, None)

    def test_explicit_modes_override_legacy_fallback_and_reject_invalid_groups(self):
        self.assertEqual(config().modality_mixing_mode, 'dynamic')
        self.assertEqual(config(dynamic_modality=False).modality_mixing_mode, 'static')
        for mode in ('dynamic', 'static', 'none', 'tiny'):
            self.assertEqual(config(modality_mixing=mode).modality_mixing_mode, mode)
        for settings in ({'modality_mixing':'bad'}, {'modality_mixing':'static', 'route_groups':4},
                         {'modality_mixing':'tiny', 'modality_embedding':'router'},
                         {'modality_mixing':'none', 'route_groups':4}):
            with self.subTest(settings=settings), self.assertRaises(ValueError): config(**settings)

    def test_tiny_and_static_models_have_identical_seeded_start_and_forward_rng(self):
        for dataset in ('iemocap', 'meld'):
            for upgrade in (False, True):
                settings = dict(temporal_upgrade=upgrade, dropout=.3, attention_dropout=.2,
                                modality_dropout=.1)
                torch.manual_seed(43)
                static = DialogueMMMixer(config(dataset, modality_mixing='static', **settings))
                rng = torch.get_rng_state()
                torch.manual_seed(43)
                tiny = DialogueMMMixer(config(dataset, modality_mixing='tiny', **settings))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                tiny_state = tiny.state_dict()
                for key, value in static.state_dict().items():
                    self.assertTrue(torch.equal(value, tiny_state[key]), key)
                self.assertEqual(sum(p.numel() for p in tiny.parameters()) -
                                 sum(p.numel() for p in static.parameters()), 1234)
                self.assertIsNone(static.auxiliary); self.assertIsNone(tiny.auxiliary)
                inputs = batch(static.config)
                for training in (False, True):
                    static.train(training); tiny.train(training)
                    torch.manual_seed(55); before = static(inputs); rng = torch.get_rng_state()
                    torch.manual_seed(55); after = tiny(inputs)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    for key in before:
                        if torch.is_tensor(before[key]):
                            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0, msg=key)
                        else: self.assertEqual(before[key], after[key])

    def test_tiny_descriptors_use_pre_norm_rms_and_ordered_cosines(self):
        layer = model_module.TinySignedModalityMixing(config(dim=4, heads=2))
        captured = []
        hook = layer.tiny_net[0].register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
        value = torch.tensor([[[[1.,2.,3.,4.], [-2.,4.,6.,8.], [3.,-1.,2.,5.]],
                               [[2.,3.,4.,5.], [9.,8.,7.,6.], [4.,5.,6.,7.]]]])
        available = torch.tensor([[[True,True,True], [True,True,False]]])
        layer(value, available, None)
        masked = value * available.unsqueeze(-1)
        rms = torch.linalg.vector_norm(masked.float(), dim=-1) / 2
        cosine = torch.stack([F.cosine_similarity(masked[:,:,i], masked[:,:,j], dim=-1, eps=1e-8)
                              for i,j in ((0,1),(0,2),(1,2))], dim=-1)
        expected = torch.cat((rms, cosine, available.float()), dim=-1)
        torch.testing.assert_close(captured[-1], expected, rtol=0, atol=0)
        layer(3*value, available, None)
        torch.testing.assert_close(captured[-1][...,:3], 3*expected[...,:3])
        torch.testing.assert_close(captured[-1][...,3:6], expected[...,3:6])
        self.assertTrue(torch.equal(captured[-1][0,1,[2,4,5,8]], torch.zeros(4)))
        hook.remove()

    def test_signed_routes_are_bounded_residuals_and_missing_rows_columns_are_zero(self):
        layer = model_module.TinySignedModalityMixing(config())
        with torch.no_grad():
            layer.mixer.weight.fill_(-.4)
            layer.tiny_net[-1].bias.copy_(torch.tensor([-100.,100.,0.]*3))
        value = torch.randn(2,4,3,16)
        available = torch.ones(2,4,3,dtype=torch.bool); available[0,1,2] = False
        _, route = layer(value, available, torch.randn(2,4,3))
        allowed = available.unsqueeze(-1) & available.unsqueeze(-2)
        reference = layer.mixer.weight.expand_as(route)
        self.assertTrue((route[allowed] < 0).all())
        self.assertTrue(((route-reference)[allowed].abs() <= .10000001).all())
        self.assertTrue(torch.equal(route[~allowed], torch.zeros_like(route[~allowed])))
        # No softmax normalization: the active row sums stay signed.
        self.assertTrue((route.sum(-1)[available] < 0).all())

    def test_tiny_zero_start_trains_output_then_hidden_and_zero_masks_are_finite(self):
        layer = model_module.TinySignedModalityMixing(config())
        self.assertEqual(sum(p.numel() for p in layer.tiny_net.parameters()), 617)
        value = torch.randn(2,4,3,16,requires_grad=True)
        available = torch.ones(2,4,3,dtype=torch.bool)
        available[0,1,2] = False; available[1,2] = False
        optimizer = torch.optim.SGD(layer.parameters(), lr=.1)
        hidden_initial = layer.tiny_net[0].weight.detach().clone()
        final_initial = layer.tiny_net[-1].weight.detach().clone()
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            result, route = layer(value, available, None)
            loss = result.square().mean(); loss.backward()
            self.assertTrue(torch.isfinite(value.grad).all())
            for parameter in layer.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
            if step == 0:
                self.assertTrue(torch.equal(layer.tiny_net[0].weight.grad,
                                            torch.zeros_like(layer.tiny_net[0].weight.grad)))
                self.assertGreater(layer.tiny_net[-1].weight.grad.abs().sum().item(), 0)
            optimizer.step()
        self.assertFalse(torch.equal(final_initial, layer.tiny_net[-1].weight))
        self.assertFalse(torch.equal(hidden_initial, layer.tiny_net[0].weight))
        self.assertTrue(torch.equal(result[~available], torch.zeros_like(result[~available])))
        self.assertTrue(torch.equal(route[1,2], torch.zeros_like(route[1,2])))

    def test_no_m_has_no_parameters_and_retains_final_multimodal_aggregation(self):
        cfg = config(modality_mixing='none', temporal_upgrade=True)
        model = DialogueMMMixer(cfg)
        for block in model.blocks:
            self.assertIsInstance(block.modality, model_module.MaskedModalityIdentity)
            self.assertEqual(sum(p.numel() for p in block.modality.parameters()), 0)
        inputs = batch(cfg); output = model(inputs)
        self.assertTrue(torch.equal(output['routes'], torch.zeros_like(output['routes'])))
        torch.testing.assert_close(output['weights'][0,0].sum(), torch.tensor(1.))
        self.assertTrue((output['weights'][0,0] > 0).all())
        loss = dialogue_loss(output, inputs['labels'])
        self.assertEqual(loss['auxiliary'].item(), 0.)
        loss['loss'].backward()
        self.assertIsNotNone(model.aggregate_score[0].weight.grad)

    def test_tiny_full_model_preserves_causality_padding_and_physical_drop_masks(self):
        for dataset in ('iemocap','meld'):
            model = DialogueMMMixer(config(dataset, modality_mixing='tiny', temporal_upgrade=True)).eval()
            inputs = batch(model.config); before = model(inputs)
            changed = {key:value.clone() for key,value in inputs.items()}
            for modality in ('t','a','v'): changed[modality][:,4:] += 11
            after = model(changed)
            torch.testing.assert_close(before['logits'][:,:4], after['logits'][:,:4], rtol=0, atol=0)
            self.assertTrue(torch.equal(before['hidden'][1,4:], torch.zeros_like(before['hidden'][1,4:])))
            self.assertTrue(torch.equal(before['hidden'][0,1,2], torch.zeros(16)))
            self.assertIsNone(before['aux_logits']); self.assertIsNone(before['uncertainty'])


if __name__ == '__main__': unittest.main()
