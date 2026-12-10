"""CLI and saved structure policy for independent L/M upgrades."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from dialogue_mixer.model import MixerConfig
import dialogue_mixer.train as train
from test_dialogue_mixer_scheduler import write_fixture


class StructureCLITests(unittest.TestCase):
    argv = ['train.py', 'train', '--dataset', 'meld', '--pickle', '/unused.pkl',
            '--output', '/unused']

    def test_structure_defaults_keep_legacy_architecture_and_training_protocol(self):
        with patch.object(sys, 'argv', self.argv), patch.object(train, 'run_training') as run:
            train.main()
        args, config = run.call_args.args
        for key, expected in [('temporal_upgrade', False), ('route_groups', 1),
                              ('modality_embedding', 'none')]:
            self.assertEqual(getattr(args, key, 'missing CLI flag'), expected)
            self.assertEqual(getattr(config, key, 'missing model field'), expected)
        self.assertTrue(args.dynamic_modality)
        self.assertEqual(args.selection, 'test')
        self.assertIsNone(args.train_ids)
        self.assertIsNone(args.test_ids)
        self.assertEqual(args.auxiliary_context, 'first_l')
        self.assertEqual(args.dropout, .4)
        self.assertTrue(args.class_weight)

    def test_independent_upgrades_map_exactly_to_model_and_cli_configuration(self):
        policies = [(['--temporal-upgrade'], (True, 1, 'none')),
                    (['--route-groups', '4', '--modality-embedding', 'router'],
                     (False, 4, 'router')),
                    (['--route-groups', '4', '--modality-embedding', 'input'],
                     (False, 4, 'input')),
                    (['--no-temporal-upgrade', '--no-dynamic-modality'],
                     (False, 1, 'none'))]
        for dataset in ('iemocap', 'meld'):
            for flags, expected in policies:
                with self.subTest(dataset=dataset, flags=flags):
                    argv = self.argv + ['--dataset', dataset] + flags
                    with patch.object(sys, 'argv', argv), \
                            patch.object(train, 'run_training') as run:
                        train.main()
                    args, config = run.call_args.args
                    actual = tuple(getattr(config, name) for name in
                                   ('temporal_upgrade', 'route_groups', 'modality_embedding'))
                    self.assertEqual(actual, expected)
                    self.assertEqual(actual, tuple(getattr(args, name) for name in
                                                   ('temporal_upgrade', 'route_groups', 'modality_embedding')))
                    self.assertEqual(config.dataset, dataset)
                    self.assertEqual(args.selection, 'test')

    def test_invalid_group_counts_and_embedding_modes_are_rejected(self):
        for flag, value in [('--route-groups', '0'), ('--route-groups', '2'),
                            ('--route-groups', '8'), ('--modality-embedding', 'per_block'),
                            ('--modality-embedding', 'invalid')]:
            with self.subTest(flag=flag, value=value), \
                    patch.object(sys, 'argv', self.argv + [flag, value]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                train.main()
            self.assertEqual(raised.exception.code, 2)

    def test_real_fixture_training_saves_structure_policy_in_config_and_checkpoint(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'features.pkl'
            write_fixture(data)
            for temporal, groups, embedding in [(False, 1, 'none'), (True, 1, 'none'),
                                                 (False, 4, 'router'), (False, 4, 'input')]:
                with self.subTest(temporal=temporal, groups=groups, embedding=embedding):
                    config = MixerConfig('iemocap', dim=8, heads=2, dropout=0.,
                                         attention_dropout=0., modality_dropout=0.,
                                         auxiliary_context='projection',
                                         temporal_upgrade=temporal, route_groups=groups,
                                         modality_embedding=embedding)
                    output = root / f'run_{temporal}_{groups}_{embedding}'
                    args = SimpleNamespace(output=str(output), epochs=1, batch_size=1,
                                           threads=1, lr=.001, weight_decay=.0001,
                                           auxiliary_weight=.3, seed=2025, device='cpu',
                                           dataset='iemocap', pickle=str(data), train_ids=None,
                                           test_ids=None, class_weight=False, server='local')
                    with redirect_stdout(io.StringIO()):
                        train.run_training(args, config)
                    saved = json.loads((output / 'config.json').read_text())
                    expected = {'temporal_upgrade': temporal, 'route_groups': groups,
                                'modality_embedding': embedding}
                    self.assertEqual(saved.get('effective_structure_policy'), expected)
                    self.assertEqual({key: saved['model'][key] for key in expected}, expected)
                    checkpoint = torch.load(output / 'best_test.pt', map_location='cpu')
                    self.assertEqual(checkpoint['config']['effective_structure_policy'], expected)
                    self.assertEqual(saved['selection'], 'strict_peak_test_wf1')


if __name__ == '__main__':
    unittest.main()
