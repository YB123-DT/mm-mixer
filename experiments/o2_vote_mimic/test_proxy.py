from unittest import TestCase
from unittest.mock import patch

import torch
from proxy import proxy, ranks, rival


class ProxyTest(TestCase):
    def test_ties_and_bounds(self):
        rank = ranks(torch.tensor([4., 3., 3., 0.]))
        self.assertEqual(rank.tolist(), [0.875, 0.5, 0.5, 0.125])
        p = torch.tensor([[1., 0., 0.], [.1, .6, .3], [.5, .3, .2]]).unsqueeze(1).expand(-1, 3, -1)
        y = torch.zeros(3, dtype=torch.long)
        with patch('torch.load', side_effect=AssertionError('unexpected cache access')):
            for key in ('entropyvote', 'constantvote'):
                t = proxy(p.requires_grad_(), y, key)
                self.assertFalse(t.requires_grad)
                self.assertTrue((t[:, 0] >= 2/3).all())
                self.assertAlmostEqual(float(t[:, 0].mean()), 5/6, places=6)
                self.assertAlmostEqual(float(t[1, 1] / t[1, 2]), 2.)
                self.assertEqual(float(t[0, 1]), float(t[0, 2]))

    def test_invariance(self):
        g = torch.Generator().manual_seed(33)
        p = torch.randn(80, 3, 7, generator=g).softmax(-1)
        y = torch.arange(80) % 7
        for m in ('entropyvote', 'constantvote'):
            t = proxy(p, y, m)
            torch.testing.assert_close(t, proxy(p.flip((0, 1)), y.flip(0), m).flip(0))
            torch.testing.assert_close(rival(t.double(), y), rival(p.double().mean(1), y))
            torch.testing.assert_close(t.sum(1), torch.ones(80))
        with self.assertRaises(ValueError):
            proxy(p, y, 'votemass')
