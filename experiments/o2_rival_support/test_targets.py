"""Check the training-only mass constraint independently of the model and datasets."""
from unittest import TestCase

import torch
from torch.nn.functional import one_hot

from decompose import decompose
from panel import recipe, transfer


class TestTargets(TestCase):
    def test_worked_example(self):
        q = torch.tensor([[.7, .2, .1]])
        votes = torch.tensor([[2., 1., 0.]])
        b = dict(p=q[:, None, :], h=votes, y=torch.tensor([0]), valid=torch.tensor([True]))
        t, _ = decompose(b, 'identity')
        torch.testing.assert_close(t, torch.tensor([[.7, .3*16/19, .3*3/19]]))
        torch.testing.assert_close(t, transfer(q, b['y'], votes / 3))

    def test_no_change(self):
        q = torch.tensor([[1., 0., 0.], [.7, .1, .2], [.2, .1, .7], [.2, .6, .2]])
        vote = torch.tensor([[0., 1., 0.], [1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
        y = torch.tensor([0, 0, 2, 1])
        use = torch.tensor([True, True, True, False])
        t, _ = decompose(dict(p=q[:, None, :], h=vote, y=y, valid=use), 'identity')
        torch.testing.assert_close(t, q)
        binary = torch.tensor([[.31, .69]])
        torch.testing.assert_close(transfer(binary, y[:1], binary.flip(1)), binary)

    def test_per_example_constraint(self):
        gen = torch.Generator().manual_seed(7)
        for c in (6, 7):
            y = torch.arange(c).repeat(12)
            h = torch.randint(0, 3, (len(y), c), generator=gen).float()
            p = torch.randn(len(y), 3, c, generator=gen).softmax(-1)
            b = dict(y=y, h=h, valid=torch.arange(len(y))>0, p=p, lengths=[c]*12)
            gt = one_hot(y, c).bool()
            q = p.mean(1)
            t, _ = decompose(b, 'identity')
            v = h / h.sum(1, keepdim=True).clamp_min(1)
            torch.testing.assert_close(t[1:], transfer(q, y, v)[1:])
            for mode in ('identity', 'classonly', 'equal', 'unaligned', 'randomize'):
                x = t if mode == 'identity' else recipe(b, mode)[0]
                self.assertTrue(torch.equal(q[gt], x[gt]))
                self.assertTrue(torch.equal(q[0], x[0]))
                torch.testing.assert_close(x.sum(1), torch.ones_like(y).float())
                self.assertTrue(torch.isfinite(x).all() and (x >= 0).all())
