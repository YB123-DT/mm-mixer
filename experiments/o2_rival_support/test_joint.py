"""Ballots with identical marginal counts can have different co-selections."""
from unittest import TestCase
import torch
from human import tally
from coannotation import together
from joint import blend, MODES
from decompose import decompose


class TestCoSelection(TestCase):
    def test_same_totals(self):
        labels = list('abc')
        co = [set('ab'),set('a'),set('c')]
        ex = [set('ac'),set('a'),set('b')]
        self.assertEqual(tally(labels, co), tally(labels, ex))
        self.assertEqual(together(labels, co)[0], [2, 1, 0])
        self.assertEqual(together(labels, ex)[0], [2, 0, 1])
        # The aggregate fractions can also change for fixed marginal counts.
        uncoupled = [set('a'),set('a'),set('bc')]
        self.assertEqual(tally(labels, co), tally(labels, uncoupled))
        self.assertEqual(together(labels, uncoupled)[0], [2, 0, 0])

    def test_allocation(self):
        b = dict(p=torch.tensor([[[.7,.1,.2]]]).repeat(5,3,1), y=torch.zeros(5,dtype=torch.long),
                 h=torch.tensor([[2.,1.,0.],[2.,1.,0.],[2.,1.,1.],[1.,0.,0.],[0.,0.,0.]]),
                 valid=torch.tensor([True,True,True,True,False]))
        co,ex = torch.tensor([1,0,1,0,0]),torch.tensor([0,1,1,0,0])
        v,t = [decompose(b,k)[0] for k in ('human','identity')]
        result = {k:blend(b,co,ex,k) for k in MODES}
        forward, w = result['joint']
        torch.testing.assert_close(w,torch.tensor([1.,0.,.5,0.,0.]))
        torch.testing.assert_close(forward[0],v[0])
        torch.testing.assert_close(forward[1],t[1])
        torch.testing.assert_close(forward[2],.5*(t[2]+v[2]))
        torch.testing.assert_close(result['reverse'][1],torch.tensor([0.,1.,.5,0.,0.]))
        torch.testing.assert_close(result['unanimous'][1],torch.tensor([1.,0.,.5,1.,0.]))
        torch.testing.assert_close(w.sort().values,result['reassign'][1].sort().values)
        for x, _ in result.values():
            torch.testing.assert_close(x[-1],b['p'][-1].mean(0))
