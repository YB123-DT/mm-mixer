"""Independent acceptance checks for fusion, signed groups and modality-specific L."""
from __future__ import annotations

from dataclasses import fields
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.model import StaticModalityMixing

ROOT = Path(__file__).resolve().parents[1]


def settings(**overrides):
    values = dict(dim=16, heads=2, layers=2, dropout=0., attention_dropout=0.,
                  modality_dropout=0., auxiliary_context='projection',
                  auxiliary_entropy=False, auxiliary_supervision=False,
                  router_entropy='none', fusion_entropy='none', dynamic_modality=False,
                  modality_mixing='static', temporal_upgrade=True)
    values.update(overrides)
    return values


def batch_for(config):
    generator = torch.Generator().manual_seed(271)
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


class ExtendedIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(51)

    def config(self, dataset='iemocap', **overrides):
        required = {'fusion_mode', 'classifier_head', 'static_groups', 'temporal_sharing'}
        self.assertTrue(required <= {f.name for f in fields(MixerConfig)},
                        'independent fusion/group/temporal configuration is missing')
        return MixerConfig(dataset, **settings(**overrides))

    def test_default_clean_full_matches_frozen_07d_source_exactly(self):
        self.config()
        reference = types.ModuleType('_extended_reference_07d46de')
        sys.modules[reference.__name__] = reference
        try:
            source = subprocess.check_output(['git', 'show', '07d46de:dialogue_mixer/model.py'],
                                             cwd=ROOT, text=True)
            exec(compile(source, '07d46de/model.py', 'exec'), reference.__dict__)
            for dataset in ('iemocap', 'meld'):
                options = settings(dropout=.3, attention_dropout=.2, modality_dropout=.2)
                torch.manual_seed(237)
                actual = DialogueMMMixer(MixerConfig(dataset, **options))
                rng = torch.get_rng_state().clone()
                torch.manual_seed(237)
                expected = reference.DialogueMMMixer(reference.MixerConfig(dataset, **options))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(actual.state_dict().keys(), expected.state_dict().keys())
                for key, tensor in actual.state_dict().items():
                    torch.testing.assert_close(tensor, expected.state_dict()[key], rtol=0, atol=0)
                batch = batch_for(actual.config)
                for training in (False, True):
                    actual.train(training); expected.train(training)
                    actual.zero_grad(set_to_none=True); expected.zero_grad(set_to_none=True)
                    torch.manual_seed(99)
                    result = actual(batch); rng = torch.get_rng_state().clone()
                    torch.manual_seed(99)
                    baseline = expected(batch)
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    self.assertEqual(result.keys(), baseline.keys())
                    for key in result:
                        if torch.is_tensor(result[key]):
                            torch.testing.assert_close(result[key], baseline[key], rtol=0, atol=0)
                        else:
                            self.assertEqual(result[key], baseline[key])
                    result['logits'].square().sum().backward()
                    baseline['logits'].square().sum().backward()
                    other = dict(expected.named_parameters())
                    for name, parameter in actual.named_parameters():
                        if parameter.grad is None:
                            self.assertIsNone(other[name].grad)
                        else:
                            torch.testing.assert_close(parameter.grad, other[name].grad, rtol=0, atol=0)
        finally:
            sys.modules.pop(reference.__name__, None)

    def test_concat_mlp_masks_missing_blocks_after_affine_layernorm(self):
        for mode in ('concat', 'weighted_concat'):
            model = DialogueMMMixer(self.config(fusion_mode=mode, classifier_head='mlp')).eval()
            batch = batch_for(model.config)
            with torch.no_grad():
                model.classifier_norm.bias.copy_(torch.arange(48).float() + 5)
            captured, normalized = [], []
            h1 = model.classifier[0].register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
            h2 = model.classifier_norm.register_forward_hook(lambda module, args, out: normalized.append(out.detach().clone()))
            output = model(batch)
            h1.remove(); h2.remove()
            present = output['dropped_available'].unsqueeze(-1).expand(-1, -1, -1, 16).reshape(2, 6, 48)
            self.assertGreater(int(normalized[0][~present].count_nonzero()), 0)
            self.assertEqual(int(captured[0][~present].count_nonzero()), 0)
            self.assertEqual(model.classifier[0].in_features, 48)
            self.assertEqual(model.classifier[0].out_features, 16)
            self.assertTrue(torch.isfinite(output['logits']).all())
            if mode == 'concat':
                self.assertIsNone(output['weights'])
                self.assertIsNone(getattr(model, 'aggregate_score', None))

    def test_concat_linear_and_weighted_concat_preserve_modality_blocks(self):
        config = self.config(fusion_mode='concat', classifier_head='linear')
        concat = DialogueMMMixer(config).eval(); batch = batch_for(config)
        result = concat(batch)
        self.assertIsInstance(concat.classifier, nn.Linear)
        self.assertEqual(concat.classifier.in_features, 48)
        self.assertIsNone(getattr(concat, 'classifier_norm', None))
        self.assertIsNone(result['weights'])
        torch.testing.assert_close(result['fused'], result['hidden'].reshape(2, 6, 48), rtol=0, atol=0)
        torch.manual_seed(38)
        summed = DialogueMMMixer(self.config()).eval()
        torch.manual_seed(38)
        weighted = DialogueMMMixer(self.config(fusion_mode='weighted_concat')).eval()
        expected, actual = summed(batch), weighted(batch)
        torch.testing.assert_close(actual['hidden'], expected['hidden'], rtol=0, atol=0)
        torch.testing.assert_close(actual['weights'], expected['weights'], rtol=0, atol=0)
        torch.testing.assert_close(actual['fused'], (actual['weights'][..., None] * actual['hidden']).reshape(2, 6, 48), rtol=0, atol=0)

    def test_raw_physical_mask_survives_a_present_vector_standardized_to_zero(self):
        model = DialogueMMMixer(self.config()).eval(); batch = batch_for(model.config)
        raw = batch['umask'][..., None].expand(-1, -1, 3).clone()
        raw[0, 1, 2] = False
        raw[0, 2].zero_()
        batch['t'][0, 1].zero_()  # A present constant vector can become zero after Z-score.
        batch['physical_available'] = raw
        result = model(batch)
        self.assertTrue(result['physical_available'][0, 1, 0])
        self.assertFalse(result['physical_available'][0, 1, 2])
        torch.testing.assert_close(result['physical_available'], raw, rtol=0, atol=0)
        self.assertEqual(int(result['hidden'][~raw].count_nonzero()), 0)
        self.assertTrue(torch.isfinite(result['logits']).all())

    def test_grouped_static_clones_the_shared_matrix_without_advancing_rng(self):
        for groups in (16, 256):
            torch.manual_seed(123)
            shared = StaticModalityMixing(self.config(dim=256, heads=8))
            rng = torch.get_rng_state().clone()
            torch.manual_seed(123)
            grouped = StaticModalityMixing(self.config(dim=256, heads=8, static_groups=groups))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            expected = shared.mixer.weight[None].expand(groups, -1, -1)
            torch.testing.assert_close(grouped.group_weights, expected, rtol=0, atol=0)
            for name in ('norm.weight', 'norm.bias', 'value.weight'):
                torch.testing.assert_close(shared.state_dict()[name], grouped.state_dict()[name], rtol=0, atol=0)
            self.assertEqual(sum(x.numel() for x in grouped.parameters()) - sum(x.numel() for x in shared.parameters()), 9 * (groups - 1))
            value = torch.randn(2, 4, 3, 256)
            available = torch.ones(2, 4, 3, dtype=torch.bool); available[0, 1, 2] = False; available[1, 2].zero_()
            shared.eval(); grouped.eval()
            expected, _ = shared(value, available, None)
            actual, route = grouped(value, available, None)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(route.shape, (2, 4, groups, 3, 3))
            self.assertEqual(int(route[0, 1, :, 2].count_nonzero()), 0)
            self.assertEqual(int(route[0, 1, :, :, 2].count_nonzero()), 0)

    def test_grouped_static_routes_corresponding_contiguous_channels_and_updates_all_groups(self):
        groups, dim = 16, 256
        layer = StaticModalityMixing(self.config(dim=dim, heads=8, static_groups=groups)).eval()
        with torch.no_grad():
            layer.value.weight.copy_(torch.eye(dim))
            layer.group_weights.zero_()
            for group in range(groups):
                for target in range(3):
                    layer.group_weights[group, target, (target + group) % 3] = (-1 if group % 2 else 1) * (group + 1) / groups
        value = torch.randn(2, 4, 3, dim)
        available = torch.ones(2, 4, 3, dtype=torch.bool); available[0, 1, 2] = False
        x = layer.norm(value) * available[..., None]
        expected = torch.zeros_like(value)
        width = dim // groups
        for group in range(groups):
            channels = slice(group * width, (group + 1) * width)
            for target in range(3):
                for source in range(3):
                    expected[:, :, target, channels] += (layer.group_weights[group, target, source]
                        * x[:, :, source, channels] * available[:, :, source, None] * available[:, :, target, None])
        actual, route = layer(value, available, None)
        torch.testing.assert_close(actual, (value + expected) * available[..., None], rtol=1e-6, atol=1e-6)
        self.assertLess(float(route.min()), 0.)
        before = layer.group_weights.detach().clone()
        optimizer = torch.optim.SGD(layer.parameters(), lr=.01)
        actual.square().sum().backward()
        gradient = layer.group_weights.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient.abs().sum((-1, -2)) > 0).all())
        optimizer.step()
        self.assertTrue((layer.group_weights.detach() != before).any((-1, -2)).all())

    def test_modality_specific_l_starts_as_shared_and_retains_common_seeded_parameters(self):
        for dataset in ('iemocap', 'meld'):
            for scope in ('qkv', 'gate', 'output', 'full'):
                torch.manual_seed(91)
                shared = DialogueMMMixer(self.config(dataset)).eval(); rng = torch.get_rng_state().clone()
                torch.manual_seed(91)
                separate = DialogueMMMixer(self.config(dataset, temporal_sharing=scope)).eval()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                baseline = shared.state_dict()
                for name, tensor in separate.state_dict().items():
                    if name in baseline:
                        torch.testing.assert_close(tensor, baseline[name], rtol=0, atol=0)
                batch = batch_for(shared.config)
                expected, actual = shared(batch), separate(batch)
                for name in ('hidden', 'fused', 'logits', 'weights', 'routes'):
                    torch.testing.assert_close(actual[name], expected[name], rtol=2e-6, atol=2e-6)
                loss = dialogue_loss(actual, batch['labels'])['loss']; loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in separate.parameters() if p.grad is not None))

    def test_all_new_modes_preserve_causality_padding_and_physical_dropout_masks(self):
        variants = [dict(fusion_mode='concat', classifier_head='mlp'),
                    dict(fusion_mode='weighted_concat', classifier_head='mlp'),
                    dict(fusion_mode='concat', classifier_head='linear'),
                    dict(static_groups=16), dict(temporal_sharing='full')]
        for options in variants:
            config = self.config(**options)
            model = DialogueMMMixer(config).eval(); batch = batch_for(config)
            original = model(batch)
            changed = {key: value.clone() for key, value in batch.items()}
            for modality in ('t', 'a', 'v'):
                changed[modality][:, 4:] = torch.randn_like(changed[modality][:, 4:]) * 100
            changed['qmask'][:, 4:] = F.one_hot(torch.ones(2, 2, dtype=torch.long), config.speakers).float()
            perturbed = model(changed)
            torch.testing.assert_close(original['logits'][:, :4], perturbed['logits'][:, :4], rtol=0, atol=0)
            self.assertEqual(int(original['logits'][~batch['umask']].count_nonzero()), 0)
            self.assertTrue(torch.isfinite(original['logits']).all())
            model.train()
            forced = original['physical_available'].clone(); forced[..., 1] = False
            model._drop_modalities = lambda physical: forced
            dropped = model(batch)
            torch.testing.assert_close(dropped['physical_available'], original['physical_available'], rtol=0, atol=0)
            self.assertEqual(int(dropped['hidden'][~forced].count_nonzero()), 0)
            if dropped['weights'] is not None:
                self.assertEqual(int(dropped['weights'][~forced].count_nonzero()), 0)
            self.assertTrue(torch.isfinite(dialogue_loss(dropped, batch['labels'])['loss']))


class GroupDiagnosticAcceptanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        path = ROOT / 'experiments/dialogue_css_extended_axes_20261210/group_diagnostics.py'
        spec = importlib.util.spec_from_file_location('_group_diagnostic_acceptance', path)
        self.diagnostics = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.diagnostics)

    def test_matrix_diversity_and_initial_parameter_updates_have_expected_values(self):
        initial = torch.eye(3).expand(3, -1, -1).clone()
        current = torch.stack((torch.eye(3), -torch.eye(3), 2 * torch.eye(3)))
        result = self.diagnostics.matrix_diagnostics(current, initial)
        self.assertEqual(result['updated_groups'], 2)
        torch.testing.assert_close(torch.tensor(result['frobenius_norm_per_group']),
                                   torch.tensor([math.sqrt(3), math.sqrt(3), 2 * math.sqrt(3)]))
        torch.testing.assert_close(torch.tensor(result['parameter_update_frobenius_norm_per_group']),
                                   torch.tensor([0., 2 * math.sqrt(3), math.sqrt(3)]))
        self.assertAlmostEqual(result['pairwise_matrix_cosine']['mean'], -1/3)
        self.assertEqual(result['pairwise_matrix_cosine']['unique_pair_count'], 3)
        zero = self.diagnostics.matrix_diagnostics(torch.zeros_like(current), initial)
        self.assertEqual(zero['pairwise_matrix_cosine']['zero_vectors'], 3)
        self.assertTrue(torch.isfinite(torch.tensor(zero['pairwise_matrix_cosine']['matrix'])).all())

    def test_pairwise_archive_is_compact_full_precision_and_excludes_raw_weights(self):
        import numpy as np
        import hashlib
        initial = torch.eye(3).expand(3, -1, -1).clone()
        current = torch.randn(3, 3, 3, dtype=torch.float64)
        matrix = self.diagnostics.matrix_diagnostics(current, initial)
        original = np.asarray(matrix['pairwise_matrix_cosine']['matrix'], dtype=np.float64)
        blocks = [dict(block=0, matrix=matrix)]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'groups.json'
            self.assertTrue(hasattr(self.diagnostics, 'save_pairwise_archive'), 'compact pairwise archive implementation is missing')
            archive = self.diagnostics.save_pairwise_archive(blocks, output)
            path = output.parent / archive['filename']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), archive['sha256'])
            with np.load(path) as arrays:
                np.testing.assert_array_equal(arrays['block_0_pairwise_matrix_cosine'], original)
                self.assertEqual(arrays['block_0_pairwise_matrix_cosine'].dtype, np.float64)
            self.assertNotIn('matrix', blocks[0]['matrix']['pairwise_matrix_cosine'])
            self.assertNotIn('weights', blocks[0]['matrix'])
            self.assertNotIn('initial_shared_matrix', blocks[0]['matrix'])
            self.assertEqual(archive['arrays']['block_0_pairwise_matrix_cosine'], [3, 3])

    def test_output_contribution_rms_uses_only_available_target_elements(self):
        config = MixerConfig('iemocap', **settings(static_groups=16))
        layer = StaticModalityMixing(config).eval()
        coefficient = torch.arange(1, 17).float() / 16
        with torch.no_grad():
            layer.value.weight.copy_(torch.eye(16))
            layer.group_weights.copy_(torch.eye(3)[None] * coefficient[:, None, None])
        value = torch.randn(2, 3, 3, 16)
        available = torch.ones(2, 3, 3, dtype=torch.bool); available[0, 1, 2] = False
        observer = self.diagnostics.ContributionAccumulator(16, 1)
        observer.observe(layer, (value, available, None))
        report = observer.report()
        expected = layer.norm(value) * available[..., None] * coefficient
        energy = expected.double().square().sum((0, 1, 2))
        torch.testing.assert_close(torch.tensor(report['m_residual_update_rms_per_group'], dtype=torch.float64),
                                   (energy / available.sum()).sqrt(), rtol=1e-12, atol=1e-12)
        self.assertEqual(report['active_target_modality_counts'], [6, 6, 5])
        self.assertEqual(report['active_feature_elements_per_group'], 17)
        self.assertAlmostEqual(sum(report['fraction_of_total_m_update_squared_norm_per_group']), 1.)
        empty = self.diagnostics.ContributionAccumulator(16, 1)
        empty.observe(layer, (value, torch.zeros_like(available), None))
        self.assertEqual(empty.report()['m_residual_update_rms_per_group'], [0.] * 16)


if __name__ == '__main__':
    unittest.main()
