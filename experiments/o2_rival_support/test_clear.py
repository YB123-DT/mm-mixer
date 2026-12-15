"""Compare fast class skill estimates to explicit excluded-dialogue loops."""
from unittest import TestCase

import torch
from torch.nn.functional import one_hot

from clear import class_skill, conditional, recipe, MODES
from decompose import decompose


class TestFallback(TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(7)
        y = torch.arange(4).repeat(7)
        gt = one_hot(y,4).float()
        vote = gt + torch.rand(len(y),4,generator=g)
        vote[:4] = gt[:4]
        valid = torch.arange(len(y))>0
        self.b = dict(y=y,p=torch.rand(len(y),3,4,generator=g).softmax(-1),
                      h=vote,valid=valid,lengths=[4,5,3,6,6,4])

    def test_nested_exclusion(self):
        b = self.b
        d = torch.arange(6).repeat_interleave(torch.tensor(b['lengths']))
        y = b['y']
        gt = one_hot(y,4).bool()
        t = conditional(b['p'].mean(1),gt)
        a = conditional(b['h'],gt)
        keep = a.sum(1)>0
        result = class_skill(y,a,t,keep,b['lengths'])
        for i, c in enumerate(y):
            others = (y==c)&keep&(d!=d[i])
            diffs = []
            for j in torch.where(others)[0]:
                ref = a[others & (d!=d[j])].double().mean(0)
                diffs.append((ref-a[j]).square().sum()-(t[j].double()-a[j]).square().sum())
            torch.testing.assert_close(result[i],torch.stack(diffs).mean(),atol=1e-10,rtol=0)
        a[:4] = 3.
        t[:4] = 5.
        keep[:4] = True
        torch.testing.assert_close(result[:4],class_skill(y,a,t,keep,b['lengths'])[:4])

    def test_fallback(self):
        b = self.b
        q = b['p'].mean(1)
        base = decompose(b,'identity')[0]
        for mode in MODES:
            t, _ = recipe(b, mode)
            self.assertTrue(torch.equal(t[0],q[0]))
            if mode != 'clearrandom':
                self.assertTrue(torch.equal(t[1:4],torch.eye(4)[1:]))
            if mode=='clearonly':
                self.assertTrue(torch.equal(t[4:],base[4:]))
            if mode=='clearmean':
                self.assertTrue(torch.equal(t[4:],q[4:]))
