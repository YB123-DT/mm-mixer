"""Explicit fusion, parameter-sharing and train-only normalization controls."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dialogue_mixer.model import DialogueMMMixer, MixerConfig
from dialogue_mixer import train
from test_dialogue_mixer_scheduler import write_fixture


class ExtendedCLITests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.argv = ['dialogue_mixer', 'train', '--dataset', 'iemocap',
                     '--pickle', '/unused/features.pkl', '--output', '/unused/output']
        self.clean = ['--no-auxiliary-entropy', '--no-auxiliary-supervision',
                      '--router-entropy', 'none', '--fusion-entropy', 'none',
                      '--modality-mixing', 'static', '--no-dynamic-modality',
                      '--temporal-upgrade', '--auxiliary-context', 'projection']

    def test_defaults_preserve_legacy_structure_and_no_normalization(self):
        with patch.object(sys, 'argv', self.argv), patch.object(train, 'run_training') as run:
            train.main()
        args, config = run.call_args.args
        self.assertTrue(hasattr(args, 'fusion_mode'), 'fusion CLI controls are missing')
        self.assertEqual((args.fusion_mode, args.classifier_head), ('weighted_sum', 'linear'))
        self.assertEqual((args.static_groups, args.temporal_sharing), (1, 'shared'))
        self.assertIsNone(args.normalization_stats)
        self.assertEqual(args.normalization_modalities, '')
        self.assertEqual(config.fusion_mode, 'weighted_sum')
        self.assertEqual(config.temporal_sharing, 'shared')
        self.assertEqual((args.dropout, args.batch_size, args.class_weight), (.4, 8, True))

    def test_all_requested_head_group_and_temporal_flags_reach_model(self):
        cases = [('weighted_sum', 'linear', 1, 'shared'),
                 ('concat', 'mlp', 1, 'shared'),
                 ('weighted_concat', 'mlp', 1, 'shared'),
                 ('concat', 'linear', 1, 'shared'),
                 ('weighted_sum', 'linear', 16, 'shared'),
                 ('weighted_sum', 'linear', 256, 'shared')]
        cases.extend(('weighted_sum', 'linear', 1, mode)
                     for mode in ('qkv', 'gate', 'output', 'full'))
        for dataset in ('iemocap', 'meld'):
            for fusion, head, groups, sharing in cases:
                with self.subTest(dataset=dataset, fusion=fusion, head=head, groups=groups, sharing=sharing):
                    argv = self.argv + ['--dataset', dataset] + self.clean + [
                        '--fusion-mode', fusion, '--classifier-head', head,
                        '--static-groups', str(groups), '--temporal-sharing', sharing]
                    with patch.object(sys, 'argv', argv), patch.object(train, 'run_training') as run:
                        train.main()
                    args, config = run.call_args.args
                    self.assertEqual((config.fusion_mode, config.classifier_head), (fusion, head))
                    self.assertEqual((config.static_groups, config.temporal_sharing), (groups, sharing))
                    self.assertFalse(config.auxiliary_entropy)

    def test_invalid_controls_and_missing_stats_are_rejected_before_training(self):
        for options in (['--fusion-mode', 'sum_concat'], ['--classifier-head', 'transformer'],
                        ['--static-groups', '4'], ['--temporal-sharing', 'ffn'],
                        ['--normalization-modalities', 'ta'],
                        ['--normalization-modalities', 'av']):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), \
                    patch.object(sys, 'argv', self.argv + options), \
                    patch.object(train, 'run_training') as run:
                with self.assertRaises(SystemExit):
                    train.main()
                run.assert_not_called()

    @staticmethod
    def arguments(data, output, **extra):
        values = dict(output=str(output), epochs=1, batch_size=1, threads=1,
                      lr=.001, weight_decay=.0001, auxiliary_weight=.3, seed=0,
                      device='cpu', dataset='iemocap', pickle=str(data), train_ids=None,
                      test_ids=None, class_weight=False, server='local')
        values.update(extra)
        return SimpleNamespace(**values)

    @staticmethod
    def config(**extra):
        options = dict(dim=16, heads=2, dropout=0., attention_dropout=0.,
                       modality_dropout=0., auxiliary_context='projection',
                       auxiliary_entropy=False, auxiliary_supervision=False,
                       router_entropy='none', fusion_entropy='none',
                       modality_mixing='static', dynamic_modality=False,
                       temporal_upgrade=True)
        options.update(extra)
        return MixerConfig('iemocap', **options)

    def test_real_trainer_saves_explicit_fusion_and_sharing_metadata(self):
        self.assertIn('fusion_mode', MixerConfig.__dataclass_fields__, 'fusion config is missing')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); data = root / 'features.pkl'; write_fixture(data)
            cases = [('weighted_sum', 'linear', 1, 'shared'),
                     ('concat', 'mlp', 1, 'shared'),
                     ('weighted_concat', 'mlp', 1, 'shared'),
                     ('concat', 'linear', 1, 'shared'),
                     ('weighted_sum', 'linear', 16, 'shared'),
                     ('weighted_sum', 'linear', 1, 'gate')]
            for index, (fusion, head, groups, sharing) in enumerate(cases):
                with self.subTest(fusion=fusion, head=head, groups=groups, sharing=sharing):
                    output = root / f'run_{index}'
                    config = self.config(fusion_mode=fusion, classifier_head=head,
                                         static_groups=groups, temporal_sharing=sharing)
                    with redirect_stdout(io.StringIO()):
                        train.run_training(self.arguments(data, output), config)
                    saved = json.loads((output / 'config.json').read_text())
                    self.assertEqual(saved.get('effective_fusion_policy'),
                                     dict(fusion_mode=fusion, classifier_head=head))
                    self.assertEqual(saved.get('effective_static_groups'), groups)
                    self.assertEqual(saved.get('effective_temporal_sharing'), sharing)
                    self.assertEqual(saved['effective_structure_policy'],
                                     dict(temporal_upgrade=True, route_groups=1, modality_embedding='none'))
                    self.assertIsNone(saved.get('normalization'))
                    checkpoint = torch.load(output / 'best_test.pt', map_location='cpu')
                    self.assertEqual(checkpoint['config']['effective_fusion_policy'], saved['effective_fusion_policy'])

    def make_normalized_run(self, root):
        from dialogue_mixer.data import CSSDialogueDataset
        from dialogue_mixer.normalization import fit_statistics
        data = root / 'features.pkl'; write_fixture(data)
        objects = pickle.loads(data.read_bytes())
        # Both raw constant audio and standardized zero audio have identical
        # projection LayerNorm outputs. A verifier that ignores the statistics
        # can otherwise accidentally replay the same predictions.
        for split in ('train', 'test'):
            objects[7][split] = np.ones((6, 1582), dtype=np.float32)
        data.write_bytes(pickle.dumps(objects))
        stats = root / 'stats.json'
        fit_statistics(CSSDialogueDataset(data, 'iemocap', 'train'), stats)
        output = root / 'normalized_run'
        with redirect_stdout(io.StringIO()):
            train.run_training(self.arguments(data, output, normalization_stats=str(stats),
                               normalization_modalities='a'), self.config())
        return output

    @staticmethod
    def run_verifier(output):
        repo = Path(__file__).resolve().parents[1]
        return subprocess.run([sys.executable, str(repo / 'experiments/dialogue_css_20261209/verify_result.py'),
                               '--code', str(repo), '--run', str(output)],
                              cwd=repo, capture_output=True, text=True)

    def test_verifier_reconstructs_normalized_data_and_marks_proof(self):
        self.assertTrue(Path(train.__file__).with_name('normalization.py').is_file())
        with tempfile.TemporaryDirectory() as temporary:
            output = self.make_normalized_run(Path(temporary))
            result = self.run_verifier(output)
            self.assertEqual(result.returncode, 0, result.stderr)
            proof = json.loads((output / 'verification.json').read_text())
            self.assertTrue(proof.get('normalization_verified'),
                            'normalization provenance was not checked by replay')
            self.assertTrue(proof['fresh_prediction_replay_exact'])

    def test_verifier_rejects_wrong_statistics_hash_even_when_raw_predictions_match(self):
        self.assertTrue(Path(train.__file__).with_name('normalization.py').is_file())
        with tempfile.TemporaryDirectory() as temporary:
            output = self.make_normalized_run(Path(temporary))
            config = json.loads((output / 'config.json').read_text())
            config['normalization']['sha256'] = '0' * 64
            (output / 'config.json').write_text(json.dumps(config))
            result = self.run_verifier(output)
            self.assertNotEqual(result.returncode, 0,
                                'a changed statistics hash must invalidate replay')

    def test_precomputed_normalization_reaches_trainer_with_original_presence_and_hash(self):
        path = Path(train.__file__).with_name('normalization.py')
        self.assertTrue(path.is_file(), 'train-only normalization support is missing')
        from dialogue_mixer.data import CSSDialogueDataset
        from dialogue_mixer.normalization import FeatureZScore, fit_statistics
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); data = root / 'features.pkl'; write_fixture(data)
            objects = pickle.loads(data.read_bytes())
            for name in ('train', 'test'):
                objects[7][name] = np.ones((6, 1582), dtype=np.float32)
                objects[8][name][0] = 0
            data.write_bytes(pickle.dumps(objects))
            stats_path = root / 'stats.json'
            fit_statistics(CSSDialogueDataset(data, 'iemocap', 'train'), stats_path)
            stats = FeatureZScore.load(stats_path, dataset='iemocap')
            captures = []
            original = DialogueMMMixer.forward
            def observe(model, batch):
                output = original(model, batch)
                captures.append((batch['a'].detach().clone(), batch['physical_available'].clone(),
                                 output['physical_available'].clone()))
                return output
            output = root / 'normalized'
            args = self.arguments(data, output, normalization_stats=str(stats_path), normalization_modalities='a')
            with patch.object(DialogueMMMixer, 'forward', observe), redirect_stdout(io.StringIO()):
                train.run_training(args, self.config())
            saved = json.loads((output / 'config.json').read_text()); meta = saved['normalization']
            self.assertEqual(meta['sha256'], hashlib.sha256(stats_path.read_bytes()).hexdigest())
            self.assertEqual(meta['modalities'], 'a')
            self.assertEqual(meta['feature_sha256'], hashlib.sha256(data.read_bytes()).hexdigest())
            self.assertEqual(meta['fit_dialogue_ids'], ['train'])
            self.assertEqual(meta['counts']['a'], 6)
            self.assertFalse(meta['test_statistics_used'])
            self.assertNotIn('mean', meta)
            self.assertNotIn('std', meta)
            self.assertTrue(all(isinstance(n, int) for n in meta['counts'].values()))
            for audio, physical, effective in captures:
                self.assertTrue(torch.equal(audio, torch.zeros_like(audio)))
                self.assertTrue(physical[..., 1].all())
                self.assertTrue(torch.equal(physical, effective))
            checkpoint = torch.load(output / 'best_test.pt', map_location='cpu')
            self.assertEqual(checkpoint['config']['normalization'], meta)
            wrong = root / 'wrong.json'
            payload = json.loads(stats_path.read_text()); payload['feature_sha256'] = '0' * 64
            wrong.write_text(json.dumps(payload))
            with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
                train.run_training(self.arguments(data, root / 'wrong_run',
                                   normalization_stats=str(wrong), normalization_modalities='a'), self.config())


if __name__ == '__main__':
    unittest.main()
