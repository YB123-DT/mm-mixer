"""Mild class weights come exclusively from the optimizer training labels."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from dialogue_mixer import loss as losses
from dialogue_mixer import train
from dialogue_mixer.model import MixerConfig
from test_dialogue_mixer_loss import fixture


def write_fixture(path, test_class=5):
    rng = np.random.default_rng(413)
    labels = {'train': [0, 0, 0, 0, 1, 2, 3, 4, 5], 'test': [test_class] * 6}
    ids = {k: list(range(len(v))) for k, v in labels.items()}
    speakers = {k: ['M' if i % 2 == 0 else 'F' for i in range(len(v))] for k, v in labels.items()}
    features = [{k: rng.normal(size=(len(v), width)).astype(np.float32) for k, v in labels.items()}
                for width in (1024, 1582, 342)]
    path.write_bytes(pickle.dumps([ids, speakers, labels, features[0], {}, {}, {},
                                  features[1], features[2], {}, ['train'], ['test']]))


class PowerWeightsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def helper(self, labels, classes, power):
        self.assertTrue(hasattr(losses, 'power_class_weights'), 'power class weights are missing')
        return losses.power_class_weights(labels, classes, power)

    def test_formula_is_class_mean_one_and_power_controls_weight_ratios(self):
        labels = [0] * 16 + [1] * 4 + [2]
        for power in (0., .25, .5, 1.):
            with self.subTest(power=power):
                actual = self.helper(labels, 3, power)
                expected = torch.tensor([16., 4., 1.], dtype=torch.float64).pow(-power)
                expected /= expected.mean()
                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-7)
                self.assertAlmostEqual(actual.mean().item(), 1., places=6)
                self.assertAlmostEqual((actual.max() / actual.min()).item(), 16. ** power, places=5)
        torch.testing.assert_close(self.helper(labels, 3, 0), torch.ones(3), rtol=0, atol=0)

    def test_zero_power_matches_unweighted_main_auxiliary_ce_and_gradients(self):
        first, labels = fixture(); second, _ = fixture()
        weights = self.helper([0, 0, 0, 1, 2], 3, 0.)
        unweighted = losses.dialogue_loss(first, labels)
        weighted = losses.dialogue_loss(second, labels, class_weights=weights)
        for key in ('main', 'auxiliary', 'loss'):
            torch.testing.assert_close(unweighted[key], weighted[key], rtol=0, atol=0)
        unweighted['loss'].backward(); weighted['loss'].backward()
        for key in ('logits', 'aux_logits'):
            torch.testing.assert_close(first[key].grad, second[key].grad, rtol=0, atol=0)

    def test_bad_labels_classes_and_powers_are_rejected(self):
        for labels in ([], [0., 1., 2.], [-1, 0, 1], [0, 1, 3], [0, 0], [[0, 1, 2]]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                self.helper(labels, 3, .25)
        for classes in (0, -1, True, 2.5):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                self.helper([0, 1, 2], classes, .25)
        for power in (-.01, float('nan'), float('inf'), -float('inf'), True, '0.25'):
            with self.subTest(power=power), self.assertRaises(ValueError):
                self.helper([0, 1, 2], 3, power)
        with self.assertRaises(ValueError):
            self.helper([0] * 16 + [1, 2], 3, 1e308)

    def test_class_mean_normalization_does_not_rescale_target_weighted_ce(self):
        output, labels = fixture()
        weight = self.helper([0] * 8 + [1] * 2 + [2], 3, .25)
        actual = losses.dialogue_loss(output, labels, class_weights=weight)['main']
        y = labels[output['umask']]
        individual = F.cross_entropy(output['logits'][output['umask']], y, reduction='none')
        expected = (individual * weight[y]).sum() / weight[y].sum()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, losses.dialogue_loss(output, labels, class_weights=weight * 7)['main'])

    def test_cli_keeps_old_defaults_maps_ffn_and_rejects_power_when_weights_off(self):
        argv = ['dialogue_mixer', 'train', '--dataset', 'iemocap', '--pickle', '/unused.pkl', '--output', '/unused']
        with patch.object(sys, 'argv', argv), patch.object(train, 'run_training') as run:
            train.main()
        args, config = run.call_args.args
        self.assertTrue(hasattr(args, 'class_weight_power'), 'class-weight-power CLI is missing')
        self.assertIsNone(args.class_weight_power)
        self.assertEqual(config.ffn_sharing, 'shared')
        with patch.object(sys, 'argv', argv + ['--class-weight', '--class-weight-power', '.25',
                                              '--ffn-sharing', 'modality']), patch.object(train, 'run_training') as run:
            train.main()
        args, config = run.call_args.args
        self.assertEqual(args.class_weight_power, .25)
        self.assertEqual(config.ffn_sharing, 'modality')
        with patch.object(sys, 'argv', argv + ['--no-class-weight', '--class-weight-power', '.25']), \
                patch.object(train, 'run_training') as run:
            with self.assertRaises(ValueError):
                train.main()
            run.assert_not_called()
        for value in ('-0.1', 'nan', 'inf'):
            with self.subTest(power=value), patch.object(sys, 'argv', argv + ['--class-weight-power', value]), \
                    patch.object(train, 'run_training') as run:
                with self.assertRaises(ValueError):
                    train.main()
                run.assert_not_called()
        with redirect_stderr(io.StringIO()), patch.object(sys, 'argv', argv + ['--ffn-sharing', 'all']):
            with self.assertRaises(SystemExit):
                train.main()

    @staticmethod
    def arguments(data, output, **extra):
        options = dict(output=str(output), epochs=1, batch_size=1, threads=1, lr=.001,
                       weight_decay=.0001, auxiliary_weight=.3, seed=0, device='cpu',
                       dataset='iemocap', pickle=str(data), train_ids=None, test_ids=None,
                       class_weight=True, server='local')
        options.update(extra)
        return SimpleNamespace(**options)

    @staticmethod
    def config(ffn_sharing='shared'):
        return MixerConfig('iemocap', dim=8, heads=2, dropout=0., attention_dropout=0.,
                           modality_dropout=0., auxiliary_entropy=False,
                           auxiliary_supervision=False, router_entropy='none', fusion_entropy='none',
                           auxiliary_context='projection', modality_mixing='static',
                           dynamic_modality=False, ffn_sharing=ffn_sharing)

    def test_real_training_records_only_training_counts_power_and_effective_ffn(self):
        self.assertIn('ffn_sharing', MixerConfig.__dataclass_fields__, 'FFN sharing control is missing')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, test_class in enumerate((0, 5)):
                data = root / f'features_{index}.pkl'; write_fixture(data, test_class)
                output = root / f'run_{index}'
                with redirect_stdout(io.StringIO()):
                    train.run_training(self.arguments(data, output, class_weight_power=.25), self.config('modality'))
                saved = json.loads((output / 'config.json').read_text())
                self.assertEqual(saved['class_weight_policy'], 'train_power_mean_one')
                self.assertEqual(saved['class_weight_power'], .25)
                self.assertEqual(saved['training']['class_weight_power'], .25)
                self.assertEqual(saved['train_class_counts'], [4, 1, 1, 1, 1, 1])
                expected = torch.tensor([4., 1., 1., 1., 1., 1.]).pow(-.25)
                expected /= expected.mean()
                torch.testing.assert_close(torch.tensor(saved['class_weights']), expected)
                self.assertAlmostEqual(saved['class_weight_ratio'], 4. ** .25, places=6)
                self.assertEqual(saved['effective_ffn_sharing'], 'modality')
                checkpoint = torch.load(output / 'best_test.pt', map_location='cpu')
                self.assertEqual(checkpoint['config']['class_weights'], saved['class_weights'])
                self.assertEqual(checkpoint['config']['effective_ffn_sharing'], 'modality')
            # Direct callers cannot sneak in a power when --class-weight is off,
            # even before the unused input file is read.
            with self.assertRaises(ValueError):
                train.run_training(self.arguments(root / 'missing.pkl', root / 'bad',
                                   class_weight=False, class_weight_power=.25), self.config())

    def test_legacy_balanced_and_unweighted_policy_remain_unchanged(self):
        self.assertIn('ffn_sharing', MixerConfig.__dataclass_fields__, 'FFN sharing control is missing')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); data = root / 'features.pkl'; write_fixture(data)
            for use_weights in (False, True):
                output = root / f'legacy_{use_weights}'
                with redirect_stdout(io.StringIO()):
                    train.run_training(self.arguments(data, output, class_weight=use_weights), self.config())
                saved = json.loads((output / 'config.json').read_text())
                self.assertEqual(saved['class_weight_policy'], 'train_balanced_N_over_Cn' if use_weights else 'none')
                self.assertIsNone(saved['class_weight_power'])
                self.assertEqual(saved['effective_ffn_sharing'], 'shared')
                if use_weights:
                    torch.testing.assert_close(torch.tensor(saved['class_weights']),
                                               losses.balanced_class_weights([0] * 4 + list(range(1, 6)), 6))
                else:
                    self.assertIsNone(saved['class_weights'])
                    self.assertIsNone(saved['class_weight_ratio'])


if __name__ == '__main__':
    unittest.main()
