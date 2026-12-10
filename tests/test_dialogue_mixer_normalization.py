"""Train-only feature standardization preserves original physical availability."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import torch

from dialogue_mixer.data import CSSDialogueDataset, INPUT_DIMS, collate_dialogues
from test_dialogue_mixer_data import fixture


class FeatureNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue((Path(__file__).resolve().parents[1]/'dialogue_mixer/normalization.py').is_file(),
                        'feature normalization implementation is missing')
        self.module = importlib.import_module('dialogue_mixer.normalization')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        values = fixture('meld')
        for m, field in (('t', 3), ('a', 7), ('v', 8)):
            values[field]['test'].fill(9999.)
        values[7]['train_short'].fill(1.)
        values[7]['train_long'][:] = np.asarray([0., 3., 5.])[:, None]
        values[8]['train_short'].fill(0.)
        values[8]['train_long'].fill(7.)
        self.path = self.root/'features.pkl'
        self.path.write_bytes(pickle.dumps(values))
        self.raw = CSSDialogueDataset(self.path, 'meld', 'train')
        self.stats_path = self.root/'stats.json'

    def fit(self, **kwargs):
        return self.module.fit_statistics(self.raw, self.stats_path, **kwargs)

    def test_fit_population_statistics_ignore_missing_and_test_and_preserve_pickle(self):
        before = self.path.read_bytes()
        torch.manual_seed(71);rng = torch.get_rng_state().clone()
        obj = self.fit()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(obj.metadata['fit_dialogue_ids'], self.raw.dialogue_ids)
        self.assertEqual(obj.metadata['feature_sha256'], hashlib.sha256(before).hexdigest())
        self.assertEqual(obj.sha256, hashlib.sha256(self.stats_path.read_bytes()).hexdigest())
        a = obj.metadata['modalities']['a']
        self.assertEqual(a['count'], 3)
        np.testing.assert_allclose(a['mean'], np.full(300, 3.), rtol=0, atol=0)
        np.testing.assert_allclose(a['std'], np.full(300, np.sqrt(8./3.)), rtol=1e-14)
        v = obj.metadata['modalities']['v']
        self.assertEqual(v['count'], 3)
        self.assertEqual(v['mean'], [7.] * 342)
        self.assertEqual(v['std'], [0.] * 342)

    def test_transform_preserves_missing_zero_and_constant_present_vectors(self):
        obj = self.fit()
        source = self.raw[1]
        original = copy.deepcopy(source)
        out = obj.transform(source, 'av')
        self.assertEqual(out['physical_available'].tolist(), [[True, False, True], [True]*3, [True]*3])
        self.assertTrue(torch.equal(out['a'][0], torch.zeros(300)))
        self.assertTrue(torch.equal(out['a'][1], torch.zeros(300)))
        self.assertTrue(out['physical_available'][1, 1])
        self.assertTrue(torch.equal(out['v'], torch.zeros(3, 342)))
        self.assertTrue(out['physical_available'][:, 2].all())
        torch.testing.assert_close(out['a'][2], torch.full((300,), 2/np.sqrt(8./3.)))
        for key in ('t', 'a', 'v', 'labels', 'qmask'):
            self.assertTrue(torch.equal(source[key], original[key]))
            self.assertNotEqual(out[key].data_ptr(), source[key].data_ptr())
        self.assertTrue(torch.equal(out['t'], source['t']))
        self.assertTrue(torch.isfinite(out['v']).all())

    def test_adapter_and_collation_preserve_raw_masks_after_zero_standardization(self):
        obj = self.fit()
        normalized = CSSDialogueDataset(self.path, 'meld', 'train', normalizer=obj,
                                        normalization_modalities='va')
        self.assertEqual(normalized.normalization_modalities, 'av')
        batch = collate_dialogues([normalized[0], normalized[1]])
        self.assertEqual(batch['physical_available'].dtype, torch.bool)
        self.assertEqual(batch['physical_available'].shape, (2, 3, 3))
        self.assertFalse(batch['physical_available'][0, 1:].any())
        self.assertTrue(batch['physical_available'][1, 1, 1])
        self.assertFalse(batch['a'][1, 1].any())
        self.assertNotIn('physical_available', collate_dialogues([self.raw[0], self.raw[1]]))
        normalized[0]['physical_available'].zero_()
        self.assertTrue(normalized[0]['physical_available'][0, 0])
        with self.assertRaisesRegex(ValueError, 'physical_available'):
            collate_dialogues([self.raw[0], normalized[1]])
        broken = normalized[0];broken['physical_available'] = torch.ones(1, 2, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, 'physical_available'):
            collate_dialogues([broken])

    def test_each_dimension_has_its_own_moments_and_small_std_uses_epsilon(self):
        values = pickle.loads(self.path.read_bytes())
        for key in ('train_short', 'train_long'):
            array = values[7][key]
            present = np.linalg.norm(array, axis=-1) > 1e-6
            array[present, 1] *= 10
            array[present, 2] = 7
            array[present, 3] *= 1e-9
        path = self.root/'per_dimension.pkl';path.write_bytes(pickle.dumps(values))
        raw = CSSDialogueDataset(path, 'meld')
        obj = self.module.fit_statistics(raw, self.root/'per_dimension.json')
        stats = obj.metadata['modalities']['a']
        np.testing.assert_allclose(stats['mean'][:3], [3., 30., 7.], atol=0, rtol=0)
        np.testing.assert_allclose(stats['std'][:3], [np.sqrt(8/3), 10*np.sqrt(8/3), 0.], rtol=1e-14)
        out = obj.transform(raw[1], 'a')
        torch.testing.assert_close(out['a'][:, 0], out['a'][:, 1])
        self.assertTrue(torch.equal(out['a'][:, 2], torch.zeros(3)))
        self.assertAlmostEqual(out['a'][2, 3].item(), .002, places=8)
        self.assertTrue(torch.isfinite(out['a']).all())

    def test_fitting_order_cannot_change_moments_and_repeated_fit_is_reproducible(self):
        first = self.fit()
        repeated = self.module.fit_statistics(self.raw, self.root/'again.json')
        self.assertEqual(first.sha256, repeated.sha256)
        reverse = self.module.fit_statistics(self.raw, self.root/'reverse.json',
                                              fit_dialogue_ids=self.raw.dialogue_ids[::-1])
        self.assertEqual(first.metadata['fit_ids_sha256'], reverse.metadata['fit_ids_sha256'])
        self.assertEqual(first.metadata['modalities'], reverse.metadata['modalities'])
        with self.assertRaises(FileExistsError):self.fit()

    def test_explicit_fit_subset_does_not_use_other_training_dialogues(self):
        ids = self.root/'ids.json';ids.write_text(json.dumps({'train':['train_short']}))
        obj = self.fit(fit_dialogue_ids=ids)
        self.assertEqual(obj.metadata['fit_dialogue_ids'], ['train_short'])
        self.assertEqual(obj.metadata['modalities']['a']['mean'], [1.] * 300)
        self.assertEqual(obj.metadata['modalities']['a']['std'], [0.] * 300)
        self.assertEqual(obj.metadata['modalities']['v']['count'], 0)
        out = obj.transform(self.raw[1], 'av')
        self.assertTrue(torch.isfinite(out['a']).all())
        self.assertTrue(torch.isfinite(out['v']).all())
        self.assertTrue(out['physical_available'][:, 2].all())

    def test_fit_rejects_nontrain_unknown_or_test_ids_and_preprocessed_input(self):
        for ids in (['test'], ['absent'], [], ['train_short', 'train_short']):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.fit(fit_dialogue_ids=ids)
        with self.assertRaises(ValueError):
            self.module.fit_statistics(CSSDialogueDataset(self.path, 'meld', 'test'), self.stats_path)
        # Explicit train adapters may contain arbitrary IDs; fitting must still reject original test IDs.
        with self.assertRaises(ValueError):
            self.module.fit_statistics(CSSDialogueDataset(self.path, 'meld', 'train', ['test']), self.stats_path)
        obj = self.fit()
        normalized = CSSDialogueDataset(self.path, 'meld', 'train', normalizer=obj, normalization_modalities='a')
        with self.assertRaises(ValueError):self.module.fit_statistics(normalized, self.root/'bad.json')
        for bad in (0., -1., float('nan')):
            with self.assertRaises(ValueError):self.fit(epsilon=bad)

    def test_load_rejects_wrong_dataset_source_dimensions_and_nonfinite_stats(self):
        obj = self.fit()
        with self.assertRaises(ValueError):self.module.FeatureZScore.load(self.stats_path, dataset='iemocap')
        with self.assertRaises(ValueError):self.module.FeatureZScore.load(self.stats_path, feature_sha256='0'*64)
        good = json.loads(self.stats_path.read_text())
        for mutation in ('mean', 'std', 'dimensions', 'counts', 'ids'):
            broken = copy.deepcopy(good)
            if mutation=='mean':broken['modalities']['a']['mean'][0] = float('nan')
            elif mutation=='std':broken['modalities']['a']['std'][0] = -1
            elif mutation=='dimensions':broken['input_dims']['a'] = 2
            elif mutation=='counts':broken['modalities']['a']['count'] = -1
            else:broken['fit_dialogue_ids'] = []
            path=self.root/f'bad_{mutation}.json';path.write_text(json.dumps(broken))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):self.module.FeatureZScore.load(path)
        for bad in ('x', 'aa', ['a']):
            with self.assertRaises(ValueError):obj.transform(self.raw[0], bad)

    def test_both_dataset_schemas_and_default_adapter_are_unchanged(self):
        for name in ('iemocap', 'meld'):
            path = self.root/f'{name}.pkl';path.write_bytes(pickle.dumps(fixture(name)))
            raw = CSSDialogueDataset(path, name)
            obj = self.module.fit_statistics(raw, self.root/f'{name}.json')
            normalized = CSSDialogueDataset(path, name, normalizer=obj, normalization_modalities='tav')
            for item, standard in zip(raw, normalized):
                self.assertEqual(standard['physical_available'].shape, (item['labels'].numel(), 3))
                for m, width in INPUT_DIMS[name].items():
                    self.assertEqual(standard[m].shape, (item['labels'].numel(), width))
                    self.assertTrue(torch.isfinite(standard[m]).all())
            no_transform = CSSDialogueDataset(path, name, normalizer=obj, normalization_modalities='')
            self.assertEqual(no_transform[0].keys(), raw[0].keys())
            self.assertTrue(torch.equal(no_transform[0]['t'], raw[0]['t']))


if __name__ == '__main__':unittest.main()
