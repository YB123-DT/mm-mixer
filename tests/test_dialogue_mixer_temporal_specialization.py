"""Modality-specific temporal transforms start from cloned shared parameters."""
from dataclasses import asdict
import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer.model import DialogueMMMixer, MixerConfig, SpeakerTemporalMixing


ROOT = Path(__file__).resolve().parents[1]
MODES = ('qkv', 'gate', 'output', 'full')


def config(dataset='iemocap', mode='qkv', **overrides):
    settings = dict(dim=16, heads=4, temporal_upgrade=True, dropout=0.,
                    attention_dropout=0., modality_dropout=0.)
    settings.update(overrides)
    values = asdict(MixerConfig(dataset, **settings))
    values['temporal_sharing'] = mode
    return SimpleNamespace(**values)


def inputs(cfg):
    value = torch.randn(2, 7, 3, cfg.dim)
    available = torch.ones(2, 7, 3, dtype=torch.bool)
    available[0, 1, 2] = False
    available[1, 5:] = False
    speakers = F.one_hot(torch.arange(7).remainder(2).expand(2, -1),
                         2 if cfg.dataset == 'iemocap' else 9).float()
    return value, available, speakers


class TemporalSpecializationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(473)
        self.assertTrue((ROOT/'dialogue_mixer/temporal_specialization.py').is_file(),
                        'modality-specific temporal implementation is missing')
        self.layer_class = importlib.import_module(
            'dialogue_mixer.temporal_specialization').ModalitySpecificTemporalMixing

    def test_selected_modules_are_independent_clones_without_extra_random_draws(self):
        for mode in MODES:
            cfg = config(mode=mode)
            torch.manual_seed(901)
            shared = SpeakerTemporalMixing(cfg)
            expected_rng = torch.get_rng_state().clone()
            torch.manual_seed(901)
            separate = self.layer_class(cfg)
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
            chosen = {'qkv'} if mode == 'qkv' else {'gate'} if mode == 'gate' else {
                'output_intra', 'output_inter'} if mode == 'output' else {
                'qkv', 'gate', 'norm', 'output_intra', 'output_inter'}
            for name in ('qkv', 'gate', 'norm', 'output_intra', 'output_inter'):
                actual, original = getattr(separate, name), getattr(shared, name)
                if name in chosen:
                    self.assertIsInstance(actual, nn.ModuleList)
                    self.assertEqual(len(actual), 3)
                    for clone in actual:
                        for key, tensor in clone.state_dict().items():
                            self.assertTrue(torch.equal(tensor, original.state_dict()[key]))
                    for key in original.state_dict():
                        pointers = [clone.state_dict()[key].data_ptr() for clone in actual]
                        self.assertEqual(len(set(pointers)), 3)
                else:
                    self.assertNotIsInstance(actual, nn.ModuleList)
                    for key, tensor in actual.state_dict().items():
                        self.assertTrue(torch.equal(tensor, original.state_dict()[key]))
            self.assertTrue(torch.equal(shared.raw_decay, separate.raw_decay))

    def test_cloned_initial_functions_and_dropout_rng_match_shared_for_both_datasets(self):
        for dataset in ('iemocap', 'meld'):
            for mode in MODES:
                cfg = config(dataset, mode, dropout=.3, attention_dropout=.2)
                torch.manual_seed(311)
                shared = SpeakerTemporalMixing(cfg)
                torch.manual_seed(311)
                separate = self.layer_class(cfg)
                values = inputs(cfg)
                for training in (False, True):
                    with self.subTest(dataset=dataset, mode=mode, training=training):
                        shared.train(training); separate.train(training)
                        torch.manual_seed(997)
                        expected = shared(*values)
                        expected_rng = torch.get_rng_state().clone()
                        torch.manual_seed(997)
                        actual = separate(*values)
                        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_parameter_deltas_include_every_independent_transform(self):
        expected = {'qkv': 393216, 'gate': 1538, 'output': 262144, 'full': 657922}
        cfg = config(dim=256, heads=8)
        base = sum(p.numel() for p in SpeakerTemporalMixing(cfg).parameters())
        for mode in MODES:
            layer = self.layer_class(config(mode=mode, dim=256, heads=8))
            self.assertEqual(sum(p.numel() for p in layer.parameters())-base,
                             expected[mode])
            self.assertEqual(tuple(layer.raw_decay.shape), (3, 2, 8))

    def test_modifying_one_modality_clone_cannot_change_other_modalities(self):
        for mode in MODES:
            cfg = config(mode=mode)
            layer = self.layer_class(cfg)
            values = inputs(cfg)
            before = layer(*values)
            name = 'qkv' if mode in ('qkv', 'full') else 'gate' if mode == 'gate' else 'output_intra'
            target = getattr(layer, name)[1]
            with torch.no_grad():
                row = 2*cfg.dim if name == 'qkv' else 0
                target.weight[row, 0].add_(.8)
            after = layer(*values)
            torch.testing.assert_close(after[:, :, (0, 2)], before[:, :, (0, 2)],
                                       rtol=0, atol=0)
            self.assertGreater((after[:, :, 1]-before[:, :, 1]).abs().max().item(), 1e-7)

    def test_all_new_parameters_receive_finite_gradients_and_independent_updates(self):
        for dataset in ('iemocap', 'meld'):
            for mode in MODES:
                cfg = config(dataset, mode)
                layer = self.layer_class(cfg)
                value, available, speakers = inputs(cfg)
                target = torch.randn_like(value)
                before = {name: p.detach().clone() for name, p in layer.named_parameters()}
                optimizer = torch.optim.AdamW(layer.parameters(), lr=.01, weight_decay=0.)
                loss = ((layer(value, available, speakers)-target)**2).mean()
                loss.backward()
                for name, param in layer.named_parameters():
                    self.assertIsNotNone(param.grad, (dataset, mode, name))
                    self.assertTrue(torch.isfinite(param.grad).all(), (dataset, mode, name))
                optimizer.step()
                for name, param in layer.named_parameters():
                    self.assertFalse(torch.equal(before[name], param), (dataset, mode, name))

    def test_missing_padding_and_no_partner_speaker_rows_are_finite(self):
        for mode in MODES:
            cfg = config(mode=mode)
            layer = self.layer_class(cfg)
            value, available, _ = inputs(cfg)
            value.requires_grad_()
            available[1] = False
            available[0, :, 2] = False
            speakers = F.one_hot(torch.zeros(2, 7, dtype=torch.long), 2).float()
            actual = layer(value, available, speakers)
            self.assertTrue(torch.isfinite(actual).all())
            self.assertTrue(torch.equal(actual[~available], torch.zeros_like(actual[~available])))
            actual.square().sum().backward()
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertTrue(torch.equal(value.grad[~available], torch.zeros_like(value.grad[~available])))

    def test_causal_and_bidirectional_history_semantics_are_preserved(self):
        for mode in MODES:
            for causal in (False, True):
                cfg = config(mode=mode, causal=causal)
                layer = self.layer_class(cfg)
                value, _, speakers = inputs(cfg)
                available = torch.ones(2, 7, 3, dtype=torch.bool)
                changed = value.clone(); changed[:, 4:, :, 0].add_(5)
                actual, future = layer(value, available, speakers), layer(changed, available, speakers)
                if causal:
                    torch.testing.assert_close(actual[:, :4], future[:, :4], rtol=0, atol=0)
                else:
                    self.assertGreater((actual[:, :4]-future[:, :4]).abs().max().item(), 1e-6)

    def test_disabled_modality_temporal_update_stays_identity(self):
        for mode in MODES:
            cfg = config(mode=mode, temporal_modalities='av')
            layer = self.layer_class(cfg)
            value, available, speakers = inputs(cfg)
            result = layer(value, available, speakers)
            torch.testing.assert_close(result[:, :, 0], value[:, :, 0]*available[:, :, 0, None],
                                       rtol=0, atol=0)

    def test_model_dispatch_retains_other_axes_and_copies_initial_function(self):
        for dataset in ('iemocap', 'meld'):
            options = dict(dim=16, heads=4, temporal_upgrade=True, dropout=.3,
                           attention_dropout=.2, modality_dropout=.2,
                           auxiliary_entropy=False, auxiliary_supervision=False,
                           router_entropy='none', fusion_entropy='none',
                           modality_mixing='static', auxiliary_context='projection')
            torch.manual_seed(463)
            shared = DialogueMMMixer(MixerConfig(dataset, **options))
            initial_rng = torch.get_rng_state().clone()
            batch = {m: torch.randn(2, 7, width) for m, width in shared.config.input_dims.items()}
            batch['umask'] = torch.tensor([[True]*7, [True]*5+[False]*2])
            batch['qmask'] = F.one_hot(torch.arange(7).remainder(2).expand(2, -1),
                                       shared.config.speakers).float()
            batch['v'][0, 2].zero_()
            for mode in MODES:
                with self.subTest(dataset=dataset, mode=mode):
                    torch.manual_seed(463)
                    separate = DialogueMMMixer(MixerConfig(dataset, temporal_sharing=mode, **options))
                    self.assertTrue(torch.equal(initial_rng, torch.get_rng_state()))
                    for reference, actual in zip(shared.blocks, separate.blocks):
                        self.assertIsInstance(actual.temporal, self.layer_class)
                        for key, tensor in reference.modality.state_dict().items():
                            self.assertTrue(torch.equal(tensor, actual.modality.state_dict()[key]))
                        for key, tensor in reference.ffn.state_dict().items():
                            self.assertTrue(torch.equal(tensor, actual.ffn.state_dict()[key]))
                    for training in (False, True):
                        shared.train(training); separate.train(training)
                        torch.manual_seed(267)
                        expected = shared(batch)
                        expected_rng = torch.get_rng_state().clone()
                        torch.manual_seed(267)
                        actual = separate(batch)
                        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                        for key in ('logits', 'fused', 'hidden', 'routes', 'weights'):
                            torch.testing.assert_close(actual[key], expected[key], rtol=1e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
