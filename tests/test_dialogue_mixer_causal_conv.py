"""Parallel causal k3 depthwise temporal branch; default path stays unchanged."""
from pathlib import Path
import subprocess
import sys
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss

ROOT = Path(__file__).resolve().parents[1]


def config(dataset='iemocap', **overrides):
    options = dict(dim=16, heads=2, dropout=0., attention_dropout=0., modality_dropout=0.,
                   auxiliary_context='projection', auxiliary_entropy=False,
                   auxiliary_supervision=False, router_entropy='none', fusion_entropy='none',
                   temporal_upgrade=True, modality_mixing='static', dynamic_modality=False,
                   fusion_mode='concat', classifier_head='linear')
    options.update(overrides)
    return MixerConfig(dataset, **options)


def batch(cfg):
    generator = torch.Generator().manual_seed(857)
    result = {m: torch.randn(2, 5, width, generator=generator) for m, width in cfg.input_dims.items()}
    result['umask'] = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    result['qmask'] = F.one_hot(torch.arange(5).remainder(2).expand(2, -1), cfg.speakers).float()
    result['labels'] = torch.arange(5).remainder(cfg.classes).expand(2, -1).clone()
    result['labels'][~result['umask']] = -100
    result['v'][0, 1].zero_()
    return result


class CausalConvTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)
        try:
            config(temporal_conv=True)
        except TypeError:
            self.fail('optional temporal_conv branch has not been implemented')

    def test_config_requires_causal_enabled_shared_temporal_axis(self):
        self.assertFalse(config().temporal_conv)
        for options in ({'temporal_conv': 1}, {'causal': False}, {'temporal_axis': False, 'temporal_upgrade': False},
                        {'temporal_sharing': 'full'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                config(**({'temporal_conv': True} | options))

    def test_default_paths_match_base_source_state_rng_outputs_and_gradients(self):
        name = '_causal_conv_reference_8c36120'
        legacy = types.ModuleType(name)
        sys.modules[name] = legacy
        try:
            source = subprocess.check_output(['git', 'show', '8c36120:dialogue_mixer/model.py'], cwd=ROOT, text=True)
            exec(compile(source, '8c36120/model.py', 'exec'), legacy.__dict__)
            for dataset in ('iemocap', 'meld'):
                for mode in ('shared', 'modality', 'exit', 'early', 'adapter32'):
                    options = dict(dim=16, heads=2, dropout=.3, attention_dropout=.1,
                                   modality_dropout=.1, auxiliary_context='projection', ffn_sharing=mode)
                    torch.manual_seed(71)
                    actual = DialogueMMMixer(MixerConfig(dataset, **options))
                    rng = torch.get_rng_state()
                    torch.manual_seed(71)
                    expected = legacy.DialogueMMMixer(legacy.MixerConfig(dataset, **options))
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(actual.state_dict().keys(), expected.state_dict().keys())
                    for key, value in actual.state_dict().items():
                        self.assertTrue(torch.equal(value, expected.state_dict()[key]), key)
                    data = batch(actual.config)
                    for training in (False, True):
                        actual.train(training); expected.train(training)
                        actual.zero_grad(set_to_none=True); expected.zero_grad(set_to_none=True)
                        torch.manual_seed(79); output = actual(data); rng = torch.get_rng_state()
                        torch.manual_seed(79); reference = expected(data)
                        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                        self.assert_outputs_equal(output, reference)
                        dialogue_loss(output, data['labels'])['loss'].backward()
                        dialogue_loss(reference, data['labels'])['loss'].backward()
                        reference_params = dict(expected.named_parameters())
                        for key, param in actual.named_parameters():
                            self.assertEqual(param.grad is None, reference_params[key].grad is None, key)
                            if param.grad is not None:
                                torch.testing.assert_close(param.grad, reference_params[key].grad, rtol=0, atol=0, msg=key)
        finally:
            sys.modules.pop(name, None)

    def assert_outputs_equal(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in actual.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0, msg=key)
            else:
                self.assertEqual(value, expected[key], key)

    def test_zero_branch_matches_common_initialization_rng_outputs_and_gradients(self):
        for dataset in ('iemocap', 'meld'):
            options = dict(dim=256, heads=8, dropout=.3, attention_dropout=.1, modality_dropout=.1)
            torch.manual_seed(41); base = DialogueMMMixer(config(dataset, **options)); rng = torch.get_rng_state()
            torch.manual_seed(41); conv = DialogueMMMixer(config(dataset, temporal_conv=True, **options))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            common = base.state_dict()
            self.assertEqual(set(conv.state_dict()) - set(common),
                             {f'blocks.{i}.temporal.local_conv.weight' for i in range(2)})
            for key, value in common.items():
                self.assertTrue(torch.equal(value, conv.state_dict()[key]), key)
            data = batch(base.config)
            for training in (False, True):
                base.train(training); conv.train(training)
                base.zero_grad(set_to_none=True); conv.zero_grad(set_to_none=True)
                torch.manual_seed(59); expected = base(data); rng = torch.get_rng_state()
                torch.manual_seed(59); actual = conv(data)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assert_outputs_equal(actual, expected)
                dialogue_loss(actual, data['labels'])['loss'].backward()
                dialogue_loss(expected, data['labels'])['loss'].backward()
                params = dict(conv.named_parameters())
                for key, param in base.named_parameters():
                    self.assertEqual(param.grad is None, params[key].grad is None, key)
                    if param.grad is not None:
                        torch.testing.assert_close(param.grad, params[key].grad, rtol=0, atol=0, msg=key)

    def test_kernel_is_shared_depthwise_current_and_two_past_taps(self):
        temporal = DialogueMMMixer(config(temporal_conv=True)).blocks[0].temporal
        conv = temporal.local_conv
        self.assertEqual((conv.in_channels, conv.out_channels, conv.groups, conv.kernel_size,
                          conv.stride, conv.dilation, conv.padding, conv.bias),
                         (16, 16, 16, (3,), (1,), (1,), (0,), None))
        temporal.norm = nn.Identity()
        value = torch.arange(2 * 5 * 3 * 16, dtype=torch.float32).reshape(2, 5, 3, 16) / 10
        active = torch.ones(2, 5, 3, dtype=torch.bool)
        for tap, lag in enumerate((2, 1, 0)):
            with torch.no_grad():
                conv.weight.zero_(); conv.weight[:, 0, tap] = 1
            expected = value.clone()
            if lag:
                expected[:, lag:] += value[:, :-lag]
            else:
                expected += value
            actual = temporal._residual(value, torch.zeros_like(value), active)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_conv_uses_masked_preln_input_and_masks_its_output(self):
        temporal = DialogueMMMixer(config(temporal_conv=True)).blocks[0].temporal
        value = torch.randn(2, 5, 3, 16)
        active = torch.ones(2, 5, 3, dtype=torch.bool)
        active[0, 1, 2] = False; active[1, 3:] = False
        with torch.no_grad():
            temporal.norm.bias.fill_(2)
            temporal.local_conv.weight.fill_(.25)
        captured = []
        hook = temporal.local_conv.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0].detach()))
        actual = temporal._residual(value, torch.zeros_like(value), active)
        hook.remove()
        expected_input = (temporal.norm(value) * active.unsqueeze(-1)).permute(0, 2, 3, 1).reshape(6, 16, 5)
        torch.testing.assert_close(captured[0], F.pad(expected_input, (2, 0)), rtol=0, atol=0)
        self.assertEqual(actual[~active].count_nonzero().item(), 0)
        altered = value.clone(); altered[~active] = 1e6
        changed = temporal._residual(altered, torch.zeros_like(value), active)
        torch.testing.assert_close(actual, changed, rtol=0, atol=0)

    def test_nonzero_conv_stays_causal_and_dialogue_isolated(self):
        model = DialogueMMMixer(config(temporal_conv=True)).eval()
        for block in model.blocks:
            nn.init.normal_(block.temporal.local_conv.weight, std=.2)
        data = batch(model.config)
        original = model(data)
        future = {key: value.clone() for key, value in data.items()}
        for m in ('t', 'a', 'v'):
            future[m][:, 3:] = torch.randn_like(future[m][:, 3:]) * 20
        changed = model(future)
        torch.testing.assert_close(original['logits'][:, :3], changed['logits'][:, :3], rtol=0, atol=0)
        separate = {key: value.clone() for key, value in data.items()}
        for m in ('t', 'a', 'v'):
            separate[m][1] = torch.randn_like(separate[m][1]) * 20
        torch.testing.assert_close(original['logits'][0], model(separate)['logits'][0], rtol=0, atol=0)
        self.assertEqual(original['hidden'][~original['available']].count_nonzero().item(), 0)
        self.assertEqual(original['logits'][~data['umask']].count_nonzero().item(), 0)

    def test_all_conv_weights_have_real_gradients_and_optimizer_updates(self):
        for dataset in ('iemocap', 'meld'):
            model = DialogueMMMixer(config(dataset, temporal_conv=True))
            parameters = [b.temporal.local_conv.weight for b in model.blocks]
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=0)
            registered = {id(p) for group in optimizer.param_groups for p in group['params']}
            self.assertTrue(all(id(p) in registered for p in parameters))
            data = batch(model.config)
            output = model(data)
            dialogue_loss(output, data['labels'])['loss'].backward()
            for param in parameters:
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertTrue((param.grad != 0).all())
            before = [param.detach().clone() for param in parameters]
            optimizer.step()
            for old, param in zip(before, parameters):
                self.assertTrue((old != param).all())
            empty = {key: value.clone() for key, value in data.items()}
            for m in ('t', 'a', 'v'):
                empty[m].zero_()
            model.zero_grad(set_to_none=True)
            output = model(empty)
            self.assertTrue(torch.isfinite(output['logits']).all())
            self.assertEqual(output['hidden'].count_nonzero().item(), 0)
            dialogue_loss(output, empty['labels'])['loss'].backward()

    def test_exact_parameter_increment_for_two_datasets(self):
        for dataset, expected in (('iemocap', 2609794), ('meld', 2279807)):
            base = DialogueMMMixer(config(dataset, dim=256, heads=8))
            conv = DialogueMMMixer(config(dataset, dim=256, heads=8, temporal_conv=True))
            count = sum(p.numel() for p in conv.parameters())
            self.assertEqual(count, expected)
            self.assertEqual(count - sum(p.numel() for p in base.parameters()), 1536)
            for block in conv.blocks:
                self.assertEqual(block.temporal.local_conv.weight.numel(), 768)
                self.assertEqual(block.temporal.local_conv.weight.count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
