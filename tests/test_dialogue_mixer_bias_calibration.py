"""Ranking and fixed bias diagnostics must not select a test-tuned model."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'experiments/dialogue_css_early_calibration_20261210/bias_calibration.py'


def fixture():
    return (np.array([[3., 1., 0.], [1., 4., 2.], [2., 0., 3.],
                      [1., 3., 0.], [3., 2., 4.], [0., 1., 3.],
                      [2., 2., 0.], [0., 3., 2.], [1., 0., 2.]]),
            np.array([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.int64))


def cache_fixture(root):
    logits, labels = fixture()
    metadata = {'original_config': {'selection': 'strict_peak_test_wf1',
                                    'train_dialogue_ids': ['tr'],
                                    'test_dialogue_ids': ['te']}}
    metadata_path = root/'metadata.json'
    metadata_path.write_text(json.dumps(metadata))
    row = {'id': 'meld_T3a_seed0', 'dataset': 'meld', 'model': 'T3a', 'seed': 0,
           'classes': ['neutral', 'joy', 'disgust'],
           'checkpoint': {'path': '/unchanged/checkpoint.pt', 'sha256': 'a'*64,
                          'selected_epoch': 3},
           'metadata_path': str(metadata_path), 'cache': {}}
    for split, dialogue in (('train', 'tr'), ('test', 'te')):
        path = root/f'{split}.npz'
        np.savez(path, logits=logits.astype(np.float32), labels=labels,
                 dialogue_ids=np.array([dialogue]*len(labels)),
                 positions=np.arange(len(labels), dtype=np.int64),
                 utterance_ids=np.array([f'{dialogue}_{i}' for i in range(len(labels))]))
        row['cache'][split] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                               'samples': len(labels), 'dialogue_ids': [dialogue],
                               'seen_by_checkpoint': split == 'train', 'fit_performed': False}
    return row


class BiasCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assert_module = SCRIPT.exists()

    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), 'bias diagnostic implementation is missing')
        spec = importlib.util.spec_from_file_location('_bias_calibration', SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_margin_definition_and_target_ranking_are_constant_bias_invariant(self):
        logits, labels = fixture()
        before = self.module.margin_scores(logits)
        for target in range(3):
            expected = logits[:, target]-np.max(np.delete(logits, target, axis=1), axis=1)
            np.testing.assert_array_equal(before[:, target], expected)
            reference = self.module.ranking_metrics(logits, labels)['classes'][target]
            for delta in self.module.BIAS_GRID:
                shifted = logits.copy(); shifted[:, target] += delta
                margin = self.module.margin_scores(shifted)[:, target]
                np.testing.assert_array_equal(margin, before[:, target]+delta)
                np.testing.assert_array_equal(np.argsort(margin, kind='stable'),
                                              np.argsort(before[:, target], kind='stable'))
                actual = self.module.ranking_metrics(shifted, labels)['classes'][target]
                self.assertEqual(reference['average_precision'], actual['average_precision'])
                self.assertEqual(reference['auroc'], actual['auroc'])

    def test_fixed_sweep_retains_every_point_and_full_class_metrics_without_best(self):
        logits, labels = fixture()
        result = self.module.single_class_bias_sweep(logits, labels)
        self.assertEqual(result['grid'], [-2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2.])
        self.assertEqual(result['selection'], 'none_fixed_diagnostic_grid')
        self.assertEqual(len(result['records']), 27)
        baseline = self.module.classification_metrics(logits, labels)
        for record in result['records']:
            self.assertNotIn('best', record)
            self.assertEqual(len(record['metrics']['classes']), 3)
            self.assertEqual(sum(record['metrics']['prediction_counts']), len(labels))
            for key in ('weighted_f1', 'accuracy', 'macro_f1', 'nll'):
                self.assertTrue(np.isfinite(record['metrics'][key]))
            if record['delta'] == 0:
                self.assertEqual(record['metrics'], baseline)

    def test_nll_fit_recovers_prior_bias_and_has_zero_mean(self):
        labels = np.array([0]*60+[1]*30+[2]*10, dtype=np.int64)
        result = self.module.fit_mean_zero_bias(np.zeros((100, 3)), labels)
        expected = np.log([.6, .3, .1]); expected -= expected.mean()
        np.testing.assert_allclose(result['bias'], expected, atol=2e-7, rtol=0)
        self.assertLess(abs(sum(result['bias'])), 1e-12)
        self.assertLess(result['final_nll'], result['initial_nll'])
        self.assertLess(result['gradient_infinity_norm'], 1e-7)
        self.assertTrue(result['converged'])
        self.assertEqual(result['dtype'], 'float64')
        self.assertEqual(result['regularization'], 'none')

    def test_zero_improvement_is_a_valid_fit_result(self):
        labels = np.array([0, 1, 2]*4, dtype=np.int64)
        result = self.module.fit_mean_zero_bias(np.zeros((12, 3)), labels)
        np.testing.assert_allclose(result['bias'], [0., 0., 0.], atol=1e-12)
        self.assertAlmostEqual(result['initial_nll'], result['final_nll'], places=12)
        self.assertTrue(result['converged'])

    def test_absent_classes_are_explicit_and_invalid_arrays_are_rejected(self):
        metrics = self.module.ranking_metrics(np.zeros((3, 3)), np.array([0, 0, 1]))
        absent = metrics['classes'][2]
        self.assertIsNone(absent['average_precision']); self.assertIsNone(absent['auroc'])
        for logits, labels in ((np.zeros((0, 3)), np.array([], dtype=int)),
                               (np.zeros((2, 1)), np.array([0, 0])),
                               (np.full((2, 3), np.nan), np.array([0, 1])),
                               (np.zeros((2, 3)), np.array([0., 1.])),
                               (np.zeros((2, 3)), np.array([0, 4]))):
            with self.assertRaises(ValueError): self.module.ranking_metrics(logits, labels)
        with self.assertRaises(ValueError):
            self.module.fit_mean_zero_bias(np.zeros((3, 3)), np.array([0, 0, 1]))

    def test_cache_default_is_evaluation_only_and_marks_exposure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); row = cache_fixture(root)
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
            with patch.object(self.module, 'fit_mean_zero_bias', side_effect=AssertionError('fit forbidden')):
                report = self.module.evaluate_cache_run(row)
            self.assertFalse(report['fit']['performed'])
            self.assertEqual(report['fit']['source'], 'none')
            self.assertTrue(report['splits']['train']['seen_by_checkpoint'])
            self.assertFalse(report['splits']['test']['seen_by_checkpoint'])
            self.assertTrue(report['splits']['test']['used_for_checkpoint_selection'])
            self.assertEqual(len(report['splits']['test']['single_class_bias_sweep']['records']), 27)
            self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()})

    def test_test_fit_tampered_cache_and_split_swaps_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); row = cache_fixture(root)
            with self.assertRaises(ValueError): self.module.evaluate_cache_run(row, fit_split='test')
            train = row['cache']['train']; test = row['cache']['test']
            row['cache']['train'], row['cache']['test'] = test, train
            with self.assertRaises(ValueError): self.module.evaluate_cache_run(row)
            row['cache']['train'], row['cache']['test'] = train, test
            with open(train['path'], 'ab') as stream: stream.write(b'changed')
            with self.assertRaises(ValueError): self.module.evaluate_cache_run(row)

    def test_explicit_train_fit_is_labeled_insample_and_never_changes_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            row = cache_fixture(Path(temporary))
            report = self.module.evaluate_cache_run(row, fit_split='train')
            self.assertTrue(report['fit']['performed'])
            self.assertTrue(report['fit']['seen_by_checkpoint'])
            self.assertEqual(report['fit']['interpretation'], 'in_sample_diagnostic_only')
            self.assertEqual(report['checkpoint'], row['checkpoint'])
            self.assertIn('bias_calibrated_metrics', report['splits']['test'])

    def test_paired_operating_point_changes_do_not_imply_target_ranking_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            reference = self.module.evaluate_cache_run(cache_fixture(Path(temporary)))
        reference['model'] = 'F1_linear'
        shifted = copy.deepcopy(reference); shifted['model'] = 'T3a'; shifted['id'] = 'meld_T3a_seed0'
        values, targets = fixture(); values[:, 2] += 1.5
        for split in ('train', 'test'):
            shifted['splits'][split]['baseline_metrics'] = self.module.classification_metrics(
                values, targets, reference['classes'])
            shifted['splits'][split]['ranking'] = self.module.ranking_metrics(
                values, targets, reference['classes'])
            shifted['splits'][split]['single_class_bias_sweep'] = self.module.single_class_bias_sweep(
                values, targets, reference['classes'])
        pairs = self.module.paired_model_comparisons([reference, shifted])
        self.assertEqual(len(pairs), 2)
        for pair in pairs:
            target = pair['classes'][2]
            self.assertEqual(target['delta_pp']['average_precision'], 0.)
            self.assertEqual(target['delta_pp']['auroc'], 0.)
            self.assertNotEqual(target['delta_pp']['f1'], 0.)
            self.assertEqual(len(pair['fixed_bias_points']), 27)
        shifted['splits']['test']['sample_index_sha256'] = 'different'
        with self.assertRaises(ValueError): self.module.paired_model_comparisons([reference, shifted])

    def test_cli_rejects_test_fit_and_more_than_two_workers(self):
        for args in (['--fit-split', 'test'], ['--workers', '3']):
            result = subprocess.run([sys.executable, str(SCRIPT), '--manifest', '/unused/manifest.json',
                                     '--output', '/unused/output', *args], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('invalid choice', result.stderr)

    def test_renamed_test_and_false_unseen_or_seen_fit_splits_are_rejected(self):
        for source, seen in (('test', False), ('train', False), ('new_holdout', True)):
            with self.subTest(source=source, seen=seen), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); row = cache_fixture(root)
                metadata_path = Path(row['metadata_path'])
                metadata = json.loads(metadata_path.read_text())
                if source == 'new_holdout':
                    values, targets = fixture(); path = root/'holdout.npz'
                    np.savez(path, logits=values, labels=targets,
                             dialogue_ids=np.array(['ho']*len(targets)),
                             positions=np.arange(len(targets), dtype=np.int64))
                    entry = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 samples=len(targets), dialogue_ids=['ho'], fit_performed=False)
                else:
                    entry = copy.deepcopy(row['cache'][source])
                entry['seen_by_checkpoint'] = seen
                row['cache']['holdout'] = entry
                metadata['original_config']['holdout_dialogue_ids'] = entry['dialogue_ids']
                metadata_path.write_text(json.dumps(metadata))
                with patch.object(self.module, 'fit_mean_zero_bias', return_value={'bias': [0., 0., 0.]}) as fit:
                    with self.assertRaises(ValueError): self.module.evaluate_cache_run(row, fit_split='holdout')
                    fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
