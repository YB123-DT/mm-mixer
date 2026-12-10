"""CLI controls and saved metadata for clean signed-modality experiments."""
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


class CleanCLITests(unittest.TestCase):
    argv = ['train.py', 'train', '--dataset', 'meld', '--pickle', '/unused.pkl',
            '--output', '/unused']
    clean_flags = ['--no-auxiliary-entropy', '--no-auxiliary-supervision',
                   '--router-entropy', 'none', '--fusion-entropy', 'none',
                   '--auxiliary-context', 'projection', '--no-class-weight']

    def test_default_mode_is_unspecified_and_preserves_legacy_protocol(self):
        with patch.object(sys, 'argv', self.argv), patch.object(train, 'run_training') as run:
            train.main()
        args, config = run.call_args.args
        self.assertIsNone(getattr(args, 'modality_mixing', 'missing CLI flag'))
        self.assertIsNone(getattr(config, 'modality_mixing', 'missing model field'))
        self.assertEqual(config.modality_mixing_mode, 'dynamic')
        self.assertTrue(args.dynamic_modality)
        self.assertEqual(args.selection, 'test')
        self.assertEqual(args.auxiliary_context, 'first_l')
        self.assertEqual(args.dropout, .4)
        self.assertTrue(args.class_weight)

    def test_clean_matrix_maps_modes_context_and_disabled_auxiliary_paths(self):
        matrix = [('C0', 'static', False, True), ('C1', 'static', True, True),
                  ('C2', 'none', True, True), ('C3', 'tiny', True, True),
                  ('C4', 'static', True, False)]
        for dataset in ('iemocap', 'meld'):
            for name, mode, temporal, causal in matrix:
                with self.subTest(dataset=dataset, variant=name):
                    argv = self.argv + ['--dataset', dataset] + self.clean_flags + [
                        '--modality-mixing', mode,
                        '--temporal-upgrade' if temporal else '--no-temporal-upgrade',
                        '--causal' if causal else '--no-causal']
                    with patch.object(sys, 'argv', argv), patch.object(train, 'run_training') as run:
                        train.main()
                    args, config = run.call_args.args
                    self.assertEqual(args.modality_mixing, mode)
                    self.assertEqual(config.modality_mixing_mode, mode)
                    self.assertEqual(config.temporal_upgrade, temporal)
                    self.assertEqual(config.causal, causal)
                    self.assertFalse(config.auxiliary_entropy)
                    self.assertFalse(config.use_auxiliary_supervision)
                    self.assertEqual(config.router_entropy_mode, 'none')
                    self.assertEqual(config.fusion_entropy_mode, 'none')
                    self.assertIsNone(args.train_ids)
                    self.assertIsNone(args.test_ids)

    def test_invalid_mode_is_rejected_before_training(self):
        with redirect_stderr(io.StringIO()), patch.object(sys, 'argv', self.argv + [
                '--modality-mixing', 'soft_signed']), patch.object(train, 'run_training') as run:
            with self.assertRaises(SystemExit):
                train.main()
        run.assert_not_called()

    def test_real_clean_trainer_records_mode_in_config_and_checkpoint(self):
        self.assertIn('modality_mixing', MixerConfig.__dataclass_fields__,
                      'independent modality mode is missing')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'features.pkl'
            write_fixture(data)
            for mode, temporal, causal in [('static', False, True), ('static', True, True),
                                            ('none', True, True), ('tiny', True, True),
                                            ('static', True, False)]:
                with self.subTest(mode=mode, temporal=temporal, causal=causal):
                    config = MixerConfig('iemocap', dim=8, heads=2, dropout=0.,
                                         attention_dropout=0., modality_dropout=0.,
                                         auxiliary_context='projection',
                                         auxiliary_entropy=False,
                                         auxiliary_supervision=False,
                                         router_entropy='none', fusion_entropy='none',
                                         dynamic_modality=False, modality_mixing=mode,
                                         temporal_upgrade=temporal, causal=causal)
                    output = root / f'run_{mode}_{temporal}_{causal}'
                    args = SimpleNamespace(output=str(output), epochs=1, batch_size=1,
                                           threads=1, lr=.001, weight_decay=.0001,
                                           auxiliary_weight=.3, seed=0, device='cpu',
                                           dataset='iemocap', pickle=str(data), train_ids=None,
                                           test_ids=None, class_weight=False, server='local')
                    with redirect_stdout(io.StringIO()):
                        train.run_training(args, config)
                    saved = json.loads((output / 'config.json').read_text())
                    self.assertEqual(saved.get('effective_modality_mixing'), mode)
                    self.assertEqual(saved['model']['modality_mixing'], mode)
                    self.assertEqual(saved['effective_structure_policy'], {
                        'temporal_upgrade': temporal, 'route_groups': 1,
                        'modality_embedding': 'none'})
                    self.assertEqual(saved['effective_auxiliary_policy'], {
                        'auxiliary_supervision': False, 'router_entropy': 'none',
                        'fusion_entropy': 'none'})
                    checkpoint = torch.load(output / 'best_test.pt', map_location='cpu')
                    self.assertEqual(checkpoint['config']['effective_modality_mixing'], mode)
                    self.assertEqual(saved['selection'], 'strict_peak_test_wf1')


if __name__ == '__main__':
    unittest.main()
