"""CLI and saved effective policy for independent auxiliary/entropy controls."""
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

from dialogue_mixer.model import MixerConfig
import dialogue_mixer.train as train


VARIANTS = {
    'A0': (False, 'none', 'none'),
    'A1': (True, 'none', 'none'),
    'A2': (True, 'concat', 'none'),
    'A3': (True, 'none', 'concat'),
    'A4': (True, 'concat', 'concat'),
    'A5': (True, 'bias', 'none'),
    'A6': (True, 'none', 'bias'),
}


class EntropyCLITests(unittest.TestCase):
    argv = ['train.py', 'train', '--dataset', 'meld', '--pickle', '/unused.pkl',
            '--output', '/unused']

    def test_new_policy_flags_default_to_legacy_without_changing_historical_defaults(self):
        with patch.object(sys, 'argv', self.argv), patch.object(train, 'run_training') as run:
            train.main()
        args, config = run.call_args.args
        for name in ('auxiliary_supervision', 'router_entropy', 'fusion_entropy'):
            self.assertIsNone(getattr(args, name, 'missing CLI field'))
            self.assertIsNone(getattr(config, name, 'missing model field'))
        self.assertTrue(config.use_auxiliary_supervision)
        self.assertEqual(config.router_entropy_mode, 'concat')
        self.assertEqual(config.fusion_entropy_mode, 'concat')
        self.assertEqual(args.auxiliary_context, 'first_l')
        self.assertTrue(args.class_weight)
        self.assertEqual(args.dropout, .4)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.lr_scheduler, 'none')
        self.assertEqual(args.selection, 'test')
        self.assertIsNone(args.train_ids)
        self.assertIsNone(args.test_ids)

    def test_seven_stage_one_policies_map_to_model_and_training_arguments(self):
        for name, (supervision, router, fusion) in VARIANTS.items():
            with self.subTest(variant=name):
                flags = ['--auxiliary-supervision' if supervision else '--no-auxiliary-supervision',
                         '--router-entropy', router, '--fusion-entropy', fusion]
                with patch.object(sys, 'argv', self.argv + flags), \
                        patch.object(train, 'run_training') as run:
                    train.main()
                args, config = run.call_args.args
                self.assertEqual(config.auxiliary_supervision, supervision)
                self.assertEqual(config.use_auxiliary_supervision, supervision)
                self.assertEqual(config.router_entropy_mode, router)
                self.assertEqual(config.fusion_entropy_mode, fusion)
                self.assertEqual(args.router_entropy, router)
                self.assertEqual(args.fusion_entropy, fusion)
                self.assertTrue(args.auxiliary_entropy)

    def test_legacy_disable_and_explicit_overrides_have_distinct_meanings(self):
        for flags, expected in [(['--no-auxiliary-entropy'], (False, 'none', 'none')),
                                (['--no-auxiliary-entropy', '--auxiliary-supervision'],
                                 (True, 'none', 'none')),
                                (['--no-auxiliary-entropy', '--router-entropy', 'bias'],
                                 (False, 'bias', 'none'))]:
            with self.subTest(flags=flags):
                with patch.object(sys, 'argv', self.argv + flags), \
                        patch.object(train, 'run_training') as run:
                    train.main()
                config = run.call_args.args[1]
                self.assertEqual((config.use_auxiliary_supervision, config.router_entropy_mode,
                                  config.fusion_entropy_mode), expected)

    def test_entropy_modes_are_validated_by_argparse(self):
        for flag in ('--router-entropy', '--fusion-entropy'):
            for value in ('', 'invalid', 'concat+bias', 'None'):
                with self.subTest(flag=flag, value=value), \
                        patch.object(sys, 'argv', self.argv + [flag, value]), \
                        redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    train.main()
                self.assertEqual(raised.exception.code, 2)

    def test_real_synthetic_trainer_records_resolved_policy_even_when_fields_are_none(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'features.pkl'
            keys = ('train', 'test')
            rng = np.random.default_rng(17)
            ids = {key: list(range(6)) for key in keys}
            speakers = {key: ['M', 'F'] * 3 for key in keys}
            labels = {key: list(range(6)) for key in keys}
            features = [{key: rng.normal(size=(6, width)).astype(np.float32)
                         for key in keys} for width in (1024, 1582, 342)]
            data.write_bytes(pickle.dumps([ids, speakers, labels, features[0], {}, {}, {},
                                           features[1], features[2], {}, ['train'], ['test']]))
            for legacy, supervision, router, fusion in [
                    (True, None, None, None), (False, None, None, None),
                    (True, True, 'bias', 'none')]:
                config = MixerConfig('iemocap', dim=8, heads=2, dropout=0.,
                                     attention_dropout=0., modality_dropout=0.,
                                     auxiliary_context='projection', auxiliary_entropy=legacy,
                                     auxiliary_supervision=supervision,
                                     router_entropy=router, fusion_entropy=fusion)
                output = root / f'run_{legacy}_{router}'
                args = SimpleNamespace(output=str(output), epochs=1, batch_size=1,
                                       threads=1, lr=.001, weight_decay=.0001,
                                       auxiliary_weight=.3, seed=2025, device='cpu',
                                       dataset='iemocap', pickle=str(data), train_ids=None,
                                       test_ids=None, class_weight=False, server='local')
                with redirect_stdout(io.StringIO()):
                    train.run_training(args, config)
                saved = json.loads((output / 'config.json').read_text())
                self.assertEqual(saved['effective_auxiliary_policy'], {
                    'auxiliary_supervision': config.use_auxiliary_supervision,
                    'router_entropy': config.router_entropy_mode,
                    'fusion_entropy': config.fusion_entropy_mode,
                })
                self.assertEqual(saved['selection'], 'strict_peak_test_wf1')
                self.assertEqual(saved['train_dialogue_ids'], ['train'])
                self.assertEqual(saved['test_dialogue_ids'], ['test'])
                checkpoint = torch.load(output / 'best_test.pt', map_location='cpu')
                self.assertEqual(checkpoint['config']['effective_auxiliary_policy'],
                                 saved['effective_auxiliary_policy'])


if __name__ == '__main__':
    unittest.main()
