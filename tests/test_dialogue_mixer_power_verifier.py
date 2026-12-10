"""Verifier acceptance for train-only mean-one power class weighting."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import io
import json
import math
from pathlib import Path
import pickle
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dialogue_mixer import MixerConfig
import dialogue_mixer.loss as loss_module
from dialogue_mixer.train import run_training

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / 'experiments/dialogue_css_20261209/verify_result.py'


def write_fixture(path, dataset):
    classes = 6 if dataset == 'iemocap' else 7
    widths = (1024, 1582 if dataset == 'iemocap' else 300, 342)
    labels = {'fit': [0] * 8 + [1] * 2 + list(range(2, classes)),
              'excluded': [classes - 1] * 11 + list(range(classes)),
              'test': list(range(classes)) + [2] * 4}
    rng = np.random.default_rng(731)
    ids = {key: list(range(len(values))) for key, values in labels.items()}
    speakers = {key: (['M' if i % 2 == 0 else 'F' for i in range(len(values))]
                      if dataset == 'iemocap' else np.eye(9)[np.arange(len(values)) % 2])
                for key, values in labels.items()}
    features = [{key: rng.normal(size=(len(values), width)).astype(np.float32)
                 for key, values in labels.items()} for width in widths]
    objects = [ids, speakers, labels, features[0], {}, {}, {}, features[1], features[2], {},
               ['fit', 'excluded'], ['test']]
    if dataset == 'meld':
        objects.append(None)
    path.write_bytes(pickle.dumps(objects))
    return [8, 2] + [1] * (classes - 2)


class PowerVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.runs = {}
        cls.counts = {}
        for dataset in ('iemocap', 'meld'):
            cls.counts[dataset] = write_fixture(cls.root / f'{dataset}.pkl', dataset)
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def require_power(self):
        self.assertTrue(hasattr(loss_module, 'power_class_weights'),
                        'power class weighting implementation is missing')

    def fixture(self, dataset, kind):
        key = dataset, kind
        if key not in self.runs:
            destination = self.root / f'{dataset}_{str(kind).replace(".", "_")}'
            weighted = kind != 'none'
            power = kind if isinstance(kind, float) else None
            args = SimpleNamespace(output=str(destination), epochs=2, batch_size=1,
                                   threads=1, lr=.001, weight_decay=.0001,
                                   auxiliary_weight=.3, seed=17, device='cpu', dataset=dataset,
                                   pickle=str(self.root / f'{dataset}.pkl'), train_ids=['fit'],
                                   test_ids=None, class_weight=weighted, class_weight_power=power,
                                   server='local', lr_scheduler='cosine')
            config = MixerConfig(dataset, dim=8, heads=2, dropout=0., attention_dropout=0.,
                                 modality_dropout=0., auxiliary_context='projection',
                                 auxiliary_entropy=False, auxiliary_supervision=False,
                                 router_entropy='none', fusion_entropy='none',
                                 dynamic_modality=False, modality_mixing='static', temporal_upgrade=True)
            with redirect_stdout(io.StringIO()):
                run_training(args, config)
            self.runs[key] = destination
        return self.runs[key]

    def verify(self, run):
        (run / 'verification.json').unlink(missing_ok=True)
        argv = [str(VERIFIER), '--code', str(ROOT), '--run', str(run)]
        with patch.object(sys, 'argv', argv), patch.object(sys, 'path', list(sys.path)), redirect_stdout(io.StringIO()):
            runpy.run_path(str(VERIFIER), run_name='__main__')
        return json.loads((run / 'verification.json').read_text())

    @contextmanager
    def changed(self, run, mutation):
        path = run / 'config.json'; original = path.read_bytes()
        cfg = json.loads(original); mutation(cfg)
        path.write_text(json.dumps(cfg, indent=2) + '\n')
        try:
            yield cfg
        finally:
            path.write_bytes(original)

    def assert_rejected(self, run, mutation):
        with self.changed(run, mutation):
            with self.assertRaises((AssertionError, ValueError)):
                self.verify(run)
            self.assertFalse((run / 'verification.json').exists())

    def test_real_training_power_zero_and_fractional_powers_verify_both_datasets(self):
        self.require_power()
        for dataset in ('iemocap', 'meld'):
            for power in (0., .15, .25):
                with self.subTest(dataset=dataset, power=power):
                    run = self.fixture(dataset, power)
                    config = json.loads((run / 'config.json').read_text())
                    self.assertEqual(config['train_class_counts'], self.counts[dataset])
                    self.assertEqual(config['train_dialogue_ids'], ['fit'])
                    self.assertEqual(config['class_weight_policy'], 'train_power_mean_one')
                    self.assertEqual(config['class_weight_power'], power)
                    counts = torch.tensor(self.counts[dataset], dtype=torch.float64)
                    expected = counts.pow(-power); expected /= expected.mean()
                    torch.testing.assert_close(torch.tensor(config['class_weights'], dtype=torch.float64),
                                               expected, rtol=2e-6, atol=1e-7)
                    proof = self.verify(run)
                    self.assertTrue(proof['class_weight_verified'])
                    self.assertTrue(proof['fresh_prediction_replay_exact'])
                    self.assertTrue(proof['lr_schedule_verified'])
                    self.assertEqual(proof['epochs'], 2)

    def test_legacy_balanced_and_unweighted_policies_still_verify(self):
        for dataset in ('iemocap', 'meld'):
            for kind in ('balanced', 'none'):
                with self.subTest(dataset=dataset, kind=kind):
                    run = self.fixture(dataset, kind)
                    proof = self.verify(run)
                    self.assertTrue(proof.get('class_weight_verified', False),
                                    'verified legacy class-weight policies must be recorded truthfully')
                    self.assertTrue(proof['fresh_prediction_replay_exact'])

    def test_tampered_power_metadata_and_invalid_powers_are_rejected(self):
        self.require_power(); run = self.fixture('iemocap', .25)
        mutations = [lambda c: c['training'].__setitem__('class_weight', False),
                     lambda c: c.__setitem__('class_weight_power', .15),
                     lambda c: c.__setitem__('class_weight_ratio', c['class_weight_ratio'] + .1)]
        for power in (-.1, float('nan'), float('inf'), True):
            def mutate(c, value=power):
                c['class_weight_power'] = value; c['training']['class_weight_power'] = value
            mutations.append(mutate)
        for index, mutation in enumerate(mutations):
            with self.subTest(mutation=index):
                self.assert_rejected(run, mutation)

    def test_tampered_vector_counts_and_effective_ffn_are_rejected(self):
        self.require_power(); run = self.fixture('meld', .15)
        def swapped(c):
            c['class_weights'][0], c['class_weights'][1] = c['class_weights'][1], c['class_weights'][0]
        mutations = [swapped,
                     lambda c: c['class_weights'].__setitem__(0, c['class_weights'][0] * 1.2),
                     lambda c: c['train_class_counts'].__setitem__(0, c['train_class_counts'][0] + 1),
                     lambda c: c.__setitem__('effective_ffn_sharing', 'modality'),
                     lambda c: c['training'].__setitem__('ffn_sharing', 'modality')]
        for index, mutation in enumerate(mutations):
            with self.subTest(mutation=index):
                self.assert_rejected(run, mutation)

    def test_records_without_weight_policy_do_not_claim_new_weight_verification(self):
        run = self.fixture('iemocap', 'none')
        def legacy(c):
            for key in ('class_weight_policy', 'class_weight_power', 'class_weight_ratio',
                        'train_class_counts', 'class_weights', 'effective_ffn_sharing'):
                c.pop(key, None)
            c['training'].pop('class_weight_power', None)
        with self.changed(run, legacy):
            proof = self.verify(run)
            self.assertTrue(proof['fresh_prediction_replay_exact'])
            self.assertNotIn('class_weight_verified', proof)


if __name__ == '__main__':
    unittest.main()
