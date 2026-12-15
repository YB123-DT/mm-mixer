"""Exercise leave-dialogue-out isolation, normalization, and mass-matched controls."""
import unittest
import torch
from reciprocal import graph, recipe, MODES


class TestReference(unittest.TestCase):
    def setUp(self):
        y = torch.arange(3).repeat(3)
        g = torch.Generator().manual_seed(4)
        p = torch.rand(9, 3, 3, generator=g).softmax(-1)
        h = torch.eye(3)[y]
        self.data = dict(y=y, p=p, lengths=[3]*3, h=h, valid=torch.ones_like(y).bool())

    def test_exclusion(self):
        y, p = self.data['y'], self.data['p'].mean(1)
        a = graph(p, y, [3]*3)
        for i in range(3):
            torch.testing.assert_close(a[0, i], (p[i+3]+p[i+6])/2)
        p[:3] = p[:3].flip(1)
        torch.testing.assert_close(a[:3], graph(p, y, [3]*3)[:3])

    def test_distribution(self):
        data = self.data
        for mode in MODES:
            t, _ = recipe(data, mode)
            self.assertTrue((t >= 0).all())
            torch.testing.assert_close(t.sum(1), torch.ones(len(t)))
            if mode != 'crowd':
                t2, _ = recipe({k: data[k] for k in ('p','y','lengths')}, mode)
                self.assertTrue(torch.equal(t, t2))
        t, _ = recipe(data, 'return')
        for mode in ['directed','flat']:
            v, _ = recipe(data, mode)
            mask = data['h'].bool()
            torch.testing.assert_close(t[mask], v[mask])

    def test_no_return(self):
        y = self.data['y']
        a = torch.eye(3)
        d = .7*a[y] + .3*a[(y+1)%3]
        cycle = dict(self.data, p=d[:,None,:].expand(-1, 3, -1))
        for mode in ['return', 'local']:
            t, _ = recipe(cycle, mode)
            torch.testing.assert_close(t, .5*(d+a[y]))

    def test_two_way(self):
        y = self.data['y']
        a = torch.eye(3)
        d = .6*a[y] + .4*a[torch.tensor([1, 0, 0])[y]]
        data = dict(self.data, p=d[:,None,:].expand(-1, 3, -1))
        for mode in ['return', 'local']:
            t, _ = recipe(data, mode)
            torch.testing.assert_close(t[:3], torch.tensor([[.55, .45, 0], [.45, .55, 0], [.2, 0, .8]]))


if __name__ == '__main__':
    unittest.main()
