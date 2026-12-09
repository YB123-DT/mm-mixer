"""Learning-rate timing and checkpoint coherence for epoch cosine runs."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import pickle
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from dialogue_mixer import MixerConfig
from dialogue_mixer.train import make_lr_scheduler, run_training


def write_fixture(path):
    keys = ('train', 'test')
    rng = np.random.default_rng(17)
    ids = {key: list(range(6)) for key in keys}
    speakers = {key: ['M', 'F'] * 3 for key in keys}
    labels = {key: list(range(6)) for key in keys}
    features = [{key: rng.normal(size=(6, width)).astype(np.float32)
                 for key in keys} for width in (1024, 1582, 342)]
    path.write_bytes(pickle.dumps([ids, speakers, labels, features[0], {}, {}, {},
                                  features[1], features[2], {}, ['train'], ['test']]))


class DialogueMixerSchedulerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_cosine_epoch_lrs_and_terminal_zero(self):
        for epochs in (2, 4):
            parameter = torch.nn.Parameter(torch.tensor(1.))
            optimizer = torch.optim.SGD([parameter], lr=.01)
            scheduler = make_lr_scheduler(optimizer, 'cosine', epochs)
            for epoch in range(1, epochs + 1):
                expected = .005 * (1 + math.cos(math.pi * (epoch-1)/epochs))
                self.assertAlmostEqual(optimizer.param_groups[0]['lr'], expected)
                optimizer.zero_grad()
                parameter.square().backward()
                optimizer.step()
                scheduler.step()
                self.assertEqual(scheduler.last_epoch, epoch)
                self.assertAlmostEqual(optimizer.param_groups[0]['lr'],
                                       .005 * (1 + math.cos(math.pi * epoch/epochs)))
            self.assertEqual(optimizer.param_groups[0]['lr'], 0.)

    def test_no_scheduler_keeps_base_lr_and_rejects_bad_policy(self):
        parameter = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.SGD([parameter], lr=.01)
        self.assertIsNone(make_lr_scheduler(optimizer, 'none', 4))
        for _ in range(4):
            optimizer.zero_grad()
            parameter.square().backward()
            optimizer.step()
            self.assertEqual(optimizer.param_groups[0]['lr'], .01)
        for policy, epochs in (('unknown', 4), ('cosine', 0)):
            with self.assertRaises(ValueError):
                make_lr_scheduler(optimizer, policy, epochs)

    def test_real_trainer_history_and_saved_scheduler_match_selected_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root/'features.pkl'
            write_fixture(data)
            for cosine in (False, True):
                with self.subTest(cosine=cosine):
                    output = root/('cosine' if cosine else 'legacy_none')
                    args = SimpleNamespace(output=str(output), epochs=4, batch_size=1,
                                           threads=1, lr=.001, weight_decay=.0001,
                                           auxiliary_weight=.3, seed=2025, device='cpu',
                                           dataset='iemocap', pickle=str(data),
                                           train_ids=None, test_ids=None, class_weight=False,
                                           server='local')
                    # The no-policy case covers callers predating the CLI field.
                    if cosine:
                        args.lr_scheduler = 'cosine'
                    config = MixerConfig('iemocap', dim=8, heads=2, dropout=0.,
                                         attention_dropout=0., modality_dropout=0.,
                                         auxiliary_context='projection')
                    with redirect_stdout(io.StringIO()):
                        run_training(args, config)
                    cfg = json.loads((output/'config.json').read_text())
                    history = json.loads((output/'history.json').read_text())
                    saved = torch.load(output/'best_test.pt', map_location='cpu')
                    selected = saved['epoch']
                    self.assertEqual(len(history), 4)
                    if cosine:
                        self.assertEqual(cfg['lr_scheduler']['T_max'], 4)
                        self.assertEqual(cfg['lr_scheduler']['eta_min'], 0.)
                        for row in history:
                            epoch = row['epoch']
                            self.assertAlmostEqual(row['learning_rate'],
                                                   .0005*(1+math.cos(math.pi*(epoch-1)/4)))
                            self.assertAlmostEqual(row['next_learning_rate'],
                                                   .0005*(1+math.cos(math.pi*epoch/4)))
                        self.assertEqual(history[-1]['next_learning_rate'], 0.)
                        self.assertEqual(saved['scheduler']['last_epoch'], selected)
                        self.assertEqual(saved['scheduler']['T_max'], 4)
                        self.assertEqual(saved['optimizer']['param_groups'][0]['lr'],
                                         history[selected-1]['next_learning_rate'])
                        self.assertEqual(saved['scheduler']['_last_lr'][0],
                                         saved['optimizer']['param_groups'][0]['lr'])
                    else:
                        self.assertNotIn('lr_scheduler', cfg)
                        self.assertNotIn('scheduler', saved)
                        self.assertTrue(all('learning_rate' not in row and
                                            'next_learning_rate' not in row for row in history))
                        self.assertEqual(saved['optimizer']['param_groups'][0]['lr'], .001)


if __name__ == '__main__':
    unittest.main()
