"""Independent behavioral checks for isolated temporal and grouped-router upgrades."""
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
from dialogue_mixer.model import DynamicModalityMixing, SpeakerTemporalMixing

ROOT = Path(__file__).resolve().parents[1]


def options(**overrides):
    values = dict(dim=16, heads=2, layers=2, dropout=0., attention_dropout=0.,
                  modality_dropout=0., auxiliary_context='projection',
                  auxiliary_supervision=True, router_entropy='concat', fusion_entropy='concat')
    values.update(overrides)
    return values


def make_batch(config):
    torch.manual_seed(826)
    batch = {m: torch.randn(2, 6, width) for m, width in config.input_dims.items()}
    batch['umask'] = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    batch['qmask'] = F.one_hot(torch.arange(6).remainder(2).expand(2, -1), config.speakers).float()
    batch['labels'] = torch.arange(6).remainder(config.classes).expand(2, -1).clone()
    batch['labels'][~batch['umask']] = -100
    batch['v'][0, 1].zero_()
    for m in ('t', 'a', 'v'):
        batch[m][0, 2].zero_()
    return batch


def copy_batch(batch):
    return {key: value.clone() for key, value in batch.items()}


def manual_temporal(module, value, available, speakers):
    """Reference each modality/head/utterance independently, without flattened axes."""
    batch, length, modalities, width = value.shape
    heads, channels = module.heads, width // module.heads
    streams = []
    for modality in range(modalities):
        active = available[:, :, modality]
        x = module.norm(value[:, :, modality]) * active.unsqueeze(-1)
        q, k, v = module.qkv(x).reshape(batch, length, 3, heads, channels).unbind(2)
        tracks, has_keys = [], []
        for relation, projection in enumerate((module.output_intra, module.output_inter)):
            output = torch.zeros_like(v)
            eligible = torch.zeros(batch, length, 1, dtype=torch.bool)
            for b in range(batch):
                for target in range(length):
                    keys = [source for source in range(target + 1)
                            if active[b, target] and active[b, source]
                            and bool(torch.equal(speakers[b, target], speakers[b, source])) == (relation == 0)]
                    if not keys:
                        continue
                    eligible[b, target] = True
                    for head in range(heads):
                        scores = torch.stack([(q[b, target, head] * k[b, source, head]).sum()
                                              / math.sqrt(channels)
                                              - F.softplus(module.raw_decay[modality, relation, head])
                                              * abs(target - source) for source in keys])
                        probabilities = scores.softmax(0)
                        output[b, target, head] = sum(probabilities[j] * v[b, source, head]
                                                     for j, source in enumerate(keys))
            tracks.append(projection(output.reshape(batch, length, width)))
            has_keys.append(eligible)
        gate = torch.sigmoid(module.gate(torch.cat((x, *tracks), -1)))
        gate = torch.where(~has_keys[1], torch.ones_like(gate), gate)
        gate = torch.where(~has_keys[0], torch.zeros_like(gate), gate)
        update = gate * tracks[0] + (1 - gate) * tracks[1]
        streams.append((value[:, :, modality] + update) * active.unsqueeze(-1))
    return torch.stack(streams, 2)


class StructureIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def config(self, dataset='iemocap', **overrides):
        required = {'temporal_upgrade', 'route_groups', 'modality_embedding'}
        self.assertTrue(required <= {field.name for field in fields(MixerConfig)},
                        'isolated L/M structure configuration is missing')
        return MixerConfig(dataset, **options(**overrides))

    def test_default_a4_matches_frozen_source_init_state_rng_outputs_and_gradients(self):
        reference = types.ModuleType('_structure_reference_227849b')
        sys.modules[reference.__name__] = reference
        try:
            source = subprocess.check_output(['git', 'show', '227849b:dialogue_mixer/model.py'], cwd=ROOT, text=True)
            exec(compile(source, '227849b/model.py', 'exec'), reference.__dict__)
            for dataset in ('iemocap', 'meld'):
                settings = options(dropout=.3, attention_dropout=.2, modality_dropout=.2)
                torch.manual_seed(312)
                actual = DialogueMMMixer(self.config(dataset, dropout=.3, attention_dropout=.2, modality_dropout=.2))
                initialization_rng = torch.get_rng_state().clone()
                torch.manual_seed(312)
                expected = reference.DialogueMMMixer(reference.MixerConfig(dataset, **settings))
                self.assertTrue(torch.equal(initialization_rng, torch.get_rng_state()))
                self.assertEqual(actual.state_dict().keys(), expected.state_dict().keys())
                for key, tensor in actual.state_dict().items():
                    torch.testing.assert_close(tensor, expected.state_dict()[key], rtol=0, atol=0)
                batch = make_batch(actual.config)
                for training in (False, True):
                    with self.subTest(dataset=dataset, training=training):
                        actual.train(training); expected.train(training)
                        actual.zero_grad(set_to_none=True); expected.zero_grad(set_to_none=True)
                        torch.manual_seed(98)
                        result = actual(batch); result_rng = torch.get_rng_state().clone()
                        torch.manual_seed(98)
                        baseline = expected(batch)
                        self.assertTrue(torch.equal(result_rng, torch.get_rng_state()))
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

    def test_temporal_decay_modality_relation_head_axes_match_independent_reference(self):
        config = self.config(temporal_upgrade=True)
        layer = SpeakerTemporalMixing(config).eval()
        batch = make_batch(config)
        value = torch.randn(2, 6, 3, config.dim)
        available = batch['umask'][..., None].expand(-1, -1, 3).clone()
        available[0, 1, 2] = False
        with torch.no_grad():
            decay = torch.tensor([[[.01, .11], [.03, .23]],
                                  [[.07, .37], [.17, .47]],
                                  [[.31, .61], [.43, .83]]])
            layer.raw_decay.copy_(torch.log(torch.expm1(decay)))
            # Different relation transforms expose accidental output sharing as well.
            layer.output_inter.weight.mul_(1.7)
            result = layer(value, available, batch['qmask'])
            expected = manual_temporal(layer, value, available, batch['qmask'])
        torch.testing.assert_close(result, expected, rtol=2e-6, atol=2e-6)

    def test_temporal_upgrade_initialization_and_reduction_to_shared_function(self):
        config = self.config(temporal_upgrade=True, heads=8)
        upgraded = SpeakerTemporalMixing(config).eval()
        self.assertEqual(tuple(upgraded.raw_decay.shape), (3, 2, 8))
        effective = F.softplus(upgraded.raw_decay)
        spectrum = torch.logspace(math.log10(.005), math.log10(.5), 8)
        torch.testing.assert_close(effective, spectrum.expand(3, 2, -1))
        self.assertNotEqual(upgraded.output_intra.weight.data_ptr(), upgraded.output_inter.weight.data_ptr())
        torch.testing.assert_close(upgraded.output_intra.weight, upgraded.output_inter.weight, rtol=0, atol=0)
        old = SpeakerTemporalMixing(self.config(heads=8)).eval()
        old_state = old.state_dict()
        with torch.no_grad():
            for name, tensor in upgraded.state_dict().items():
                if name in old_state and name != 'raw_decay':
                    tensor.copy_(old_state[name])
            upgraded.output_intra.weight.copy_(old.output.weight)
            upgraded.output_inter.weight.copy_(old.output.weight)
            upgraded.raw_decay.fill_(math.log(math.expm1(.05)))
        batch = make_batch(config)
        value = torch.randn(2, 6, 3, config.dim)
        available = batch['umask'][..., None].expand(-1, -1, 3)
        torch.testing.assert_close(upgraded(value, available, batch['qmask']),
                                   old(value, available, batch['qmask']), rtol=0, atol=0)

    def test_grouped_routes_mix_only_their_matching_channel_slice(self):
        config = self.config(route_groups=4, router_entropy='none')
        layer = DynamicModalityMixing(config).eval()
        layer.norm = nn.Identity()
        maps = ((0, 1, 2), (1, 0, 2), (2, 2, 2), (0, 0, 0))
        with torch.no_grad():
            layer.value.weight.copy_(torch.eye(config.dim))
            for parameter in layer.router.parameters():
                parameter.zero_()
            bias = torch.full((4, 3, 3), -80.)
            for group, sources in enumerate(maps):
                for target, source in enumerate(sources):
                    bias[group, target, source] = 80.
            layer.router[-1].bias.copy_(bias.flatten())
        value = torch.arange(2 * 3 * 3 * config.dim).float().reshape(2, 3, 3, config.dim) / 10
        available = torch.ones(2, 3, 3, dtype=torch.bool)
        result, routes = layer(value, available, None)
        self.assertEqual(tuple(routes.shape), (2, 3, 4, 3, 3))
        width = config.dim // 4
        expected_update = torch.cat([value[:, :, list(sources), group * width:(group + 1) * width]
                                     for group, sources in enumerate(maps)], -1)
        torch.testing.assert_close(result, value + expected_update, rtol=0, atol=0)
        torch.testing.assert_close(routes.sum(-1), torch.ones(2, 3, 4, 3), rtol=0, atol=0)

    def test_router_embedding_is_one_shared_parameter_and_does_not_change_auxiliary_inputs(self):
        config = self.config(route_groups=4, modality_embedding='router')
        model = DialogueMMMixer(config).eval()
        embeddings = [(name, parameter) for name, parameter in model.named_parameters() if 'modality_embed' in name]
        self.assertEqual(len(embeddings), 1)
        self.assertEqual(embeddings[0][0], 'modality_embed')
        self.assertEqual(tuple(model.modality_embed.shape), (1, 1, 3, config.dim))
        self.assertEqual(model.modality_embed.numel(), 3 * config.dim)
        self.assertEqual(int(model.modality_embed.count_nonzero()), 0)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        self.assertEqual(sum(p is model.modality_embed for g in optimizer.param_groups for p in g['params']), 1)
        received = []
        def capture(module, args, kwargs):
            embedding = kwargs.get('modality_embed')
            if embedding is None and len(args) > 3:
                embedding = args[3]
            received.append(embedding)
        handles = [block.modality.register_forward_pre_hook(capture, with_kwargs=True) for block in model.blocks]
        batch = make_batch(config)
        with torch.no_grad():
            original = model(batch)
            model.modality_embed.copy_(torch.randn_like(model.modality_embed))
            changed = model(batch)
        for handle in handles:
            handle.remove()
        self.assertEqual(len(received), 2 * config.layers)
        self.assertTrue(all(t is model.modality_embed for t in received))
        torch.testing.assert_close(original['auxiliary_hidden'], changed['auxiliary_hidden'], rtol=0, atol=0)
        torch.testing.assert_close(original['aux_logits'], changed['aux_logits'], rtol=0, atol=0)
        self.assertFalse(torch.equal(original['routes'], changed['routes']))

    def test_zero_embedding_positions_agree_but_nonzero_input_embedding_reaches_auxiliary_head(self):
        router = DialogueMMMixer(self.config(route_groups=4, modality_embedding='router')).eval()
        inputs = DialogueMMMixer(self.config(route_groups=4, modality_embedding='input')).eval()
        inputs.load_state_dict(router.state_dict(), strict=True)
        batch = make_batch(router.config)
        with torch.no_grad():
            first = router(batch); second = inputs(batch)
            for key in ('logits', 'routes', 'weights', 'aux_logits'):
                torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
            inputs.modality_embed.copy_(torch.randn_like(inputs.modality_embed))
            changed = inputs(batch)
        self.assertFalse(torch.equal(second['aux_logits'], changed['aux_logits']))
        torch.testing.assert_close(changed['aux_logits'][0, 1, 2], torch.zeros(inputs.config.classes), rtol=0, atol=0)

    def test_upgrades_keep_causality_masks_and_train_every_new_parameter(self):
        variants = ({'temporal_upgrade': True},
                    {'route_groups': 4, 'modality_embedding': 'router'},
                    {'route_groups': 4, 'modality_embedding': 'input'})
        for dataset in ('iemocap', 'meld'):
            for variant in variants:
                with self.subTest(dataset=dataset, variant=variant):
                    model = DialogueMMMixer(self.config(dataset, **variant)).eval()
                    batch = make_batch(model.config)
                    future = copy_batch(batch)
                    for modality in ('t', 'a', 'v'):
                        future[modality][:, 4:] += torch.randn_like(future[modality][:, 4:]) * 9
                    original = model(batch); perturbed = model(future)
                    torch.testing.assert_close(original['logits'][:, :4], perturbed['logits'][:, :4], rtol=0, atol=0)
                    self.assertTrue(all(torch.isfinite(t).all() for t in original.values() if torch.is_tensor(t)))
                    self.assertEqual(int(original['hidden'][0, 2].count_nonzero()), 0)
                    self.assertEqual(int(original['weights'][0, 2].count_nonzero()), 0)
                    self.assertEqual(int(original['hidden'][0, 1, 2].count_nonzero()), 0)
                    self.assertEqual(int(original['logits'][1, 4:].count_nonzero()), 0)
                    allowed = original['available'].unsqueeze(-1) & original['available'].unsqueeze(-2)
                    routes = original['routes']
                    if model.config.route_groups == 4:
                        allowed = allowed.unsqueeze(2)
                    self.assertEqual(int(routes.masked_select(~allowed.unsqueeze(0).expand_as(routes)).count_nonzero()), 0)
                    expected_sums = original['available'].to(routes.dtype)
                    if model.config.route_groups == 4:
                        expected_sums = expected_sums.unsqueeze(2)
                    torch.testing.assert_close(routes.sum(-1), expected_sums.unsqueeze(0).expand_as(routes.sum(-1)))
                    optimizer = torch.optim.SGD(model.parameters(), lr=.03)
                    selected = {name: p.detach().clone() for name, p in model.named_parameters()
                                if any(token in name for token in ('raw_decay', 'output_intra', 'output_inter'))
                                and variant.get('temporal_upgrade')
                                or name == 'modality_embed'
                                or ('.modality.router.' in name and variant.get('route_groups') == 4)}
                    dialogue_loss(original, batch['labels'])['loss'].backward()
                    parameters = dict(model.named_parameters())
                    for name in selected:
                        self.assertIsNotNone(parameters[name].grad, name)
                        self.assertTrue(torch.isfinite(parameters[name].grad).all(), name)
                        self.assertGreater(float(parameters[name].grad.abs().sum()), 0, name)
                    optimizer.step()
                    for name, before in selected.items():
                        self.assertFalse(torch.equal(before, parameters[name]), name)

    def test_forced_main_modality_dropout_keeps_physical_auxiliary_supervision(self):
        variants = ({'temporal_upgrade': True},
                    {'route_groups': 4, 'modality_embedding': 'router'},
                    {'route_groups': 4, 'modality_embedding': 'input'})
        for variant in variants:
            with self.subTest(variant=variant):
                model = DialogueMMMixer(self.config(modality_dropout=.1, **variant)).train()
                if hasattr(model, 'modality_embed'):
                    with torch.no_grad():
                        model.modality_embed.copy_(torch.randn_like(model.modality_embed))
                batch = make_batch(model.config)
                with patch.object(model, '_drop_modalities', side_effect=lambda mask: mask):
                    full = model(batch)
                physical = full['physical_available'].clone()
                dropped = physical.clone(); dropped[0, 0, 0] = False
                with patch.object(model, '_drop_modalities', return_value=dropped):
                    masked = model(batch)
                self.assertTrue(torch.equal(masked['physical_available'], physical))
                self.assertTrue(torch.equal(masked['auxiliary_available'], physical))
                self.assertTrue(torch.equal(masked['dropped_available'], dropped))
                torch.testing.assert_close(masked['auxiliary_hidden'], full['auxiliary_hidden'], rtol=0, atol=0)
                torch.testing.assert_close(masked['aux_logits'], full['aux_logits'], rtol=0, atol=0)
                self.assertGreater(float(masked['auxiliary_hidden'][0, 0, 0].abs().sum()), 0)
                self.assertEqual(int(masked['hidden'][0, 0, 0].count_nonzero()), 0)
                self.assertEqual(float(masked['weights'][0, 0, 0]), 0)

    def test_each_upgrade_preserves_the_other_axis_parameter_shapes(self):
        for dataset in ('iemocap', 'meld'):
            baseline = DialogueMMMixer(self.config(dataset))
            temporal = DialogueMMMixer(self.config(dataset, temporal_upgrade=True))
            modality = DialogueMMMixer(self.config(dataset, route_groups=4, modality_embedding='router'))
            for index in range(2):
                self.assertEqual({k: tuple(v.shape) for k, v in baseline.blocks[index].modality.state_dict().items()},
                                 {k: tuple(v.shape) for k, v in temporal.blocks[index].modality.state_dict().items()})
                self.assertEqual({k: tuple(v.shape) for k, v in baseline.blocks[index].temporal.state_dict().items()},
                                 {k: tuple(v.shape) for k, v in modality.blocks[index].temporal.state_dict().items()})


if __name__ == '__main__':
    unittest.main()
