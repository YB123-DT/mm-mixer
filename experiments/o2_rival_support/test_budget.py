"""Test supervision isolation and complete rotation of the three teacher seeds."""
import unittest
import torch
from budget import direct, recipe, pool, sources, TRIOS, SEEDS


class TestBudget(unittest.TestCase):
    def test_without_teacher(self):
        b = dict(y=torch.tensor([0, 1, 1]), h=torch.tensor([[1., .5], [1., 0.], [0., 0.]]),
                 valid=torch.tensor([True, False, True]))
        v = direct(b)
        torch.testing.assert_close(v, torch.tensor([[2/3, 1/3], [0., 1.], [0., 1.]]))
        for mode in ('direct', 'halfvote'):
            t, _ = recipe(b, mode)
            altered = dict(b, p=torch.full((3, 3, 2), float('nan')))
            self.assertTrue(torch.equal(t, recipe(altered, mode)[0]))

    def test_rotation(self):
        g = torch.Generator().manual_seed(12)
        ce, panel = [torch.rand(8, 3, 6, generator=g).softmax(-1) for _ in range(2)]
        q = .5 * (ce.mean(1) + panel.mean(1))
        torch.testing.assert_close(pool(ce, panel, 'six'), q)
        for subset in (TRIOS[:3], TRIOS[3:]):
            outputs = []
            for mode in subset:
                a, v = sources(mode)
                self.assertEqual(tuple(sorted(a+v)), SEEDS)
                x = pool(ce, panel, mode)
                outputs.append(x)
                for bank, active in ((ce, a), (panel, v)):
                    for j, s in enumerate(SEEDS):
                        if s not in active:
                            old = bank[:, j].clone()
                            bank[:, j] = float('nan')
                            self.assertTrue(torch.equal(x, pool(ce, panel, mode)))
                            bank[:, j] = old
            torch.testing.assert_close(torch.stack(outputs).mean(0), q)
        with self.assertRaises(ValueError):
            sources('onece12')
