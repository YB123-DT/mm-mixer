"""Independent behavioral acceptance for clean signed static/TinyNet controls."""
from __future__ import annotations

from dataclasses import fields
import math
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.model import SpeakerTemporalMixing

ROOT = Path(__file__).resolve().parents[1]


def settings(**overrides):
    values = dict(dim=16, heads=2, layers=2, dropout=0., attention_dropout=0.,
                  modality_dropout=0., auxiliary_context='projection',
                  auxiliary_entropy=False, auxiliary_supervision=False,
                  router_entropy='none', fusion_entropy='none', dynamic_modality=False)
    values.update(overrides)
    return values


def batch_for(config):
    generator = torch.Generator().manual_seed(714)
    batch = {m: torch.randn(2, 6, width, generator=generator)
             for m, width in config.input_dims.items()}
    batch['umask'] = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    batch['qmask'] = F.one_hot(torch.arange(6).remainder(2).expand(2, -1), config.speakers).float()
    batch['labels'] = torch.arange(6).remainder(config.classes).expand(2, -1).clone()
    batch['labels'][~batch['umask']] = -100
    batch['v'][0, 1].zero_()
    for modality in ('t', 'a', 'v'):
        batch[modality][0, 2].zero_()
    return batch


class CleanIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)

    def config(self, dataset='iemocap', **overrides):
        self.assertIn('modality_mixing', {f.name for f in fields(MixerConfig)},
                      'independent clean modality-mixing configuration is missing')
        return MixerConfig(dataset, **settings(**overrides))

    def test_legacy_default_matches_frozen_c24_source_including_gradients(self):
        self.config()
        reference = types.ModuleType('_clean_reference_c24b136')
        sys.modules[reference.__name__] = reference
        try:
            source = subprocess.check_output(['git', 'show', 'c24b136:dialogue_mixer/model.py'],
                                             cwd=ROOT, text=True)
            exec(compile(source, 'c24b136/model.py', 'exec'), reference.__dict__)
            for dataset in ('iemocap', 'meld'):
                options = dict(dim=16, heads=2, dropout=.3, attention_dropout=.2,
                               modality_dropout=.2, auxiliary_context='projection')
                torch.manual_seed(231)
                actual = DialogueMMMixer(MixerConfig(dataset, **options))
                rng = torch.get_rng_state().clone()
                torch.manual_seed(231)
                expected = reference.DialogueMMMixer(reference.MixerConfig(dataset, **options))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(actual.state_dict().keys(), expected.state_dict().keys())
                for key, tensor in actual.state_dict().items():
                    torch.testing.assert_close(tensor, expected.state_dict()[key], rtol=0, atol=0)
                batch = batch_for(actual.config)
                for training in (False, True):
                    actual.train(training); expected.train(training)
                    actual.zero_grad(set_to_none=True); expected.zero_grad(set_to_none=True)
                    torch.manual_seed(97)
                    result = actual(batch); rng = torch.get_rng_state().clone()
                    torch.manual_seed(97)
                    baseline = expected(batch)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(result.keys(), baseline.keys())
                    for key in result:
                        if torch.is_tensor(result[key]):
                            torch.testing.assert_close(result[key], baseline[key], rtol=0, atol=0)
                        else:
                            self.assertEqual(result[key], baseline[key])
                    for output in (result, baseline):
                        (output['logits'].square().sum() + output['aux_logits'].square().sum()).backward()
                    other = dict(expected.named_parameters())
                    for name, parameter in actual.named_parameters():
                        if parameter.grad is None:
                            self.assertIsNone(other[name].grad)
                        else:
                            torch.testing.assert_close(parameter.grad, other[name].grad, rtol=0, atol=0)
        finally:
            sys.modules.pop(reference.__name__, None)

    def test_tiny_and_static_clean_full_have_identical_initial_main_path_and_rng(self):
        for dataset in ('iemocap', 'meld'):
            options = dict(temporal_upgrade=True, dropout=.3, attention_dropout=.2, modality_dropout=.2)
            torch.manual_seed(87)
            static = DialogueMMMixer(self.config(dataset, modality_mixing='static', **options))
            rng = torch.get_rng_state().clone()
            torch.manual_seed(87)
            tiny = DialogueMMMixer(self.config(dataset, modality_mixing='tiny', **options))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in tiny.parameters()) - sum(p.numel() for p in static.parameters()), 1234)
            for name, value in static.state_dict().items():
                torch.testing.assert_close(value, tiny.state_dict()[name], rtol=0, atol=0)
            self.assertIsNone(static.auxiliary); self.assertIsNone(tiny.auxiliary)
            for block in tiny.blocks:
                self.assertEqual(sum(p.numel() for p in block.modality.tiny_net.parameters()), 617)
                self.assertEqual(int(block.modality.tiny_net[-1].weight.count_nonzero()), 0)
                self.assertEqual(int(block.modality.tiny_net[-1].bias.count_nonzero()), 0)
            self.assertNotEqual(tiny.blocks[0].modality.tiny_net[0].weight.data_ptr(),
                                tiny.blocks[1].modality.tiny_net[0].weight.data_ptr())
            batch = batch_for(static.config)
            for training in (False, True):
                with self.subTest(dataset=dataset, training=training):
                    static.train(training); tiny.train(training)
                    static.zero_grad(set_to_none=True); tiny.zero_grad(set_to_none=True)
                    torch.manual_seed(73)
                    expected = static(batch); rng = torch.get_rng_state().clone()
                    torch.manual_seed(73)
                    actual = tiny(batch)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(actual.keys(), expected.keys())
                    for key in actual:
                        if torch.is_tensor(actual[key]):
                            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                        else:
                            self.assertEqual(actual[key], expected[key])
                    for output in (expected, actual):
                        dialogue_loss(output, batch['labels'])['loss'].backward()
                    other = dict(tiny.named_parameters())
                    for name, parameter in static.named_parameters():
                        if parameter.grad is None:
                            self.assertIsNone(other[name].grad)
                        else:
                            torch.testing.assert_close(parameter.grad, other[name].grad, rtol=0, atol=0)

    def test_tiny_last_layer_updates_first_and_hidden_layer_updates_afterward(self):
        layer = DialogueMMMixer(self.config(modality_mixing='tiny')).blocks[0].modality
        value = torch.randn(2, 4, 3, 16)
        available = torch.ones(2, 4, 3, dtype=torch.bool)
        optimizer = torch.optim.SGD(layer.parameters(), lr=.05)
        initial = {name: p.detach().clone() for name, p in layer.tiny_net.named_parameters()}
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            output, route = layer(value, available, None)
            (output.square().mean() + route.square().sum()).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in layer.tiny_net.parameters()))
            if step == 0:
                self.assertEqual(int(layer.tiny_net[0].weight.grad.count_nonzero()), 0)
                self.assertGreater(int(layer.tiny_net[-1].weight.grad.count_nonzero()), 0)
            optimizer.step()
            if step == 0:
                torch.testing.assert_close(layer.tiny_net[0].weight, initial['0.weight'], rtol=0, atol=0)
                self.assertFalse(torch.equal(layer.tiny_net[-1].weight, initial['2.weight']))
        for name, p in layer.tiny_net.named_parameters():
            self.assertFalse(torch.equal(p, initial[name]), name)

    def test_tiny_descriptor_measures_pre_norm_amplitude_and_correct_pairs(self):
        layer = DialogueMMMixer(self.config(modality_mixing='tiny')).blocks[0].modality.eval()
        value = torch.randn(2, 4, 3, 16)
        available = torch.ones(2, 4, 3, dtype=torch.bool)
        available[0, 0, 2] = False; available[1, 2].zero_()
        inputs = []
        hook = layer.tiny_net.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach().clone()))
        layer(value, available, None); layer(value * 3, available, None); hook.remove()
        masked = value * available[..., None]
        rms = masked.square().mean(-1).sqrt()
        pairs = torch.stack([F.cosine_similarity(masked[:, :, a], masked[:, :, b], dim=-1, eps=1e-8)
                             * (available[:, :, a] & available[:, :, b])
                             for a, b in ((0, 1), (0, 2), (1, 2))], -1)
        expected = torch.cat((rms, pairs, available.float()), -1)
        torch.testing.assert_close(inputs[0], expected)
        torch.testing.assert_close(inputs[1][..., :3], inputs[0][..., :3] * 3)
        torch.testing.assert_close(inputs[1][..., 3:], inputs[0][..., 3:])

    def test_tiny_route_is_signed_bounded_and_matches_manual_value_residual(self):
        config = self.config(dim=8, modality_mixing='tiny')
        layer = DialogueMMMixer(config).blocks[0].modality.eval()
        layer.norm = nn.Identity()
        static = torch.tensor([[-1., .2, -.4], [.3, -.8, .5], [.1, -.6, -.7]])
        offsets = torch.tensor([4., -4., 0., -2., 2., 1., 3., -3., .5])
        with torch.no_grad():
            layer.mixer.weight.copy_(static)
            layer.value.weight.copy_(torch.eye(8))
            layer.tiny_net[-1].weight.zero_(); layer.tiny_net[-1].bias.copy_(offsets)
        value = torch.arange(2 * 3 * 3 * 8).reshape(2, 3, 3, 8).float() / 20
        available = torch.ones(2, 3, 3, dtype=torch.bool); available[0, 1, 2] = False
        output, route = layer(value, available, None)
        allowed = available[..., :, None] & available[..., None, :]
        expected = (static + .1 * offsets.tanh().reshape(3, 3)).expand(2, 3, 3, 3) * allowed
        torch.testing.assert_close(route, expected, rtol=0, atol=0)
        self.assertLess(float(route[1, 0, 0, 0]), 0)
        self.assertFalse(torch.allclose(route.sum(-1), torch.ones_like(route.sum(-1))))
        self.assertLessEqual(float((route - static.expand_as(route) * allowed).abs().max()), .1000001)
        expected_output = (value + expected @ (value * available[..., None])) * available[..., None]
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)

    def test_zero_and_absent_modalities_have_finite_gradients_and_cannot_route(self):
        layer = DialogueMMMixer(self.config(modality_mixing='tiny')).blocks[0].modality.eval()
        with torch.no_grad():
            layer.tiny_net[-1].weight.fill_(.03)
        empty = torch.zeros(2, 3, 3, 16, requires_grad=True)
        available = torch.zeros(2, 3, 3, dtype=torch.bool)
        output, route = layer(empty, available, None)
        (output.square().sum() + route.square().sum()).backward()
        self.assertTrue(torch.isfinite(empty.grad).all())
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in layer.parameters()))
        self.assertEqual(int(output.count_nonzero()), 0); self.assertEqual(int(route.count_nonzero()), 0)
        value = torch.randn(2, 3, 3, 16)
        available.fill_(True); available[..., 2] = False
        changed = value.clone(); changed[..., 2, :] = torch.randn_like(changed[..., 2, :]) * 10000
        a, ar = layer(value, available, None); b, br = layer(changed, available, None)
        torch.testing.assert_close(ar, br, rtol=0, atol=0)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(int(ar[..., 2, :].count_nonzero()), 0)
        self.assertEqual(int(ar[..., :, 2].count_nonzero()), 0)

    def test_without_m_retains_final_multimodal_aggregation_and_trainable_classifier(self):
        for dataset in ('iemocap', 'meld'):
            config = self.config(dataset, temporal_upgrade=True, modality_mixing='none')
            model = DialogueMMMixer(config)
            for block in model.blocks:
                self.assertEqual(sum(p.numel() for p in block.modality.parameters()), 0)
                value = torch.randn(2, 4, 3, config.dim)
                available = torch.ones(2, 4, 3, dtype=torch.bool); available[0, 0, 2] = False
                result, route = block.modality(value, available, None)
                torch.testing.assert_close(result, value * available[..., None], rtol=0, atol=0)
                self.assertEqual(int(route.count_nonzero()), 0)
            batch = batch_for(config); result = model(batch)
            self.assertIsNone(model.auxiliary); self.assertIsNone(result['aux_logits'])
            self.assertIsNone(result['uncertainty']); self.assertIsNone(result['routing_uncertainty'])
            self.assertEqual(model.aggregate_score[0].in_features, config.dim + 1)
            torch.testing.assert_close(result['fused'], (result['weights'][..., None] * result['hidden']).sum(2), rtol=0, atol=0)
            self.assertTrue((result['weights'][0, 0] > 0).all())
            loss = dialogue_loss(result, batch['labels']); self.assertEqual(float(loss['auxiliary']), 0.)
            loss['loss'].backward()
            self.assertGreater(int(model.classifier.weight.grad.count_nonzero()), 0)
            for modality in ('t', 'a', 'v'):
                self.assertTrue(torch.isfinite(model.projections[modality][1].weight.grad).all())
                self.assertGreater(int(model.projections[modality][1].weight.grad.count_nonzero()), 0)

    def test_clean_matrix_preserves_causality_masks_and_bidirectional_control_uses_future(self):
        variants = (('static', False, True), ('static', True, True), ('none', True, True),
                    ('tiny', True, True), ('static', True, False))
        for dataset in ('iemocap', 'meld'):
            for mixing, upgrade, causal in variants:
                config = self.config(dataset, modality_mixing=mixing, temporal_upgrade=upgrade, causal=causal)
                model = DialogueMMMixer(config).eval(); batch = batch_for(config)
                result = model(batch)
                self.assertTrue(torch.isfinite(result['logits']).all())
                self.assertEqual(int(result['logits'][~batch['umask']].count_nonzero()), 0)
                self.assertEqual(int(result['hidden'][~result['dropped_available']].count_nonzero()), 0)
                if causal:
                    changed = {k: v.clone() for k, v in batch.items()}
                    for modality in ('t', 'a', 'v'):
                        changed[modality][:, 4:] = torch.randn_like(changed[modality][:, 4:]) * 10
                    torch.testing.assert_close(result['logits'][:, :3], model(changed)['logits'][:, :3], rtol=0, atol=0)
                forced = result['physical_available'].clone(); forced[..., 1] = False
                model.train()
                with patch.object(model, '_drop_modalities', return_value=forced):
                    dropped = model(batch)
                torch.testing.assert_close(dropped['physical_available'], result['physical_available'], rtol=0, atol=0)
                self.assertEqual(int(dropped['hidden'][..., 1, :].count_nonzero()), 0)
                self.assertEqual(int(dropped['weights'][..., 1].count_nonzero()), 0)
                self.assertIsNone(dropped['aux_logits'])
        config = self.config(dim=8, temporal_upgrade=True, modality_mixing='static', causal=False)
        layer = SpeakerTemporalMixing(config).eval()
        with torch.no_grad():
            layer.qkv.weight.zero_(); layer.qkv.weight[16:].copy_(torch.eye(8))
            layer.output_intra.weight.copy_(torch.eye(8)); layer.output_inter.weight.copy_(torch.eye(8))
            layer.gate.weight.zero_(); layer.gate.bias.zero_()
        value = torch.zeros(1, 3, 3, 8)
        changed = value.clone(); changed[:, 2, :, 0] = 4.
        available = torch.ones(1, 3, 3, dtype=torch.bool)
        speakers = F.one_hot(torch.zeros(1, 3, dtype=torch.long), config.speakers).float()
        self.assertFalse(torch.equal(layer(value, available, speakers)[:, 0], layer(changed, available, speakers)[:, 0]))
        layer.causal = True
        torch.testing.assert_close(layer(value, available, speakers)[:, 0], layer(changed, available, speakers)[:, 0], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
