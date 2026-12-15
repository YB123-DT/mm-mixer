import unittest
from unittest.mock import patch

import torch
from transfer import build, mask_input
from specialist import evaluate, run


class TransferTest(unittest.TestCase):
    def test_target(self):
        g = torch.Generator().manual_seed(13)
        p, t = torch.randn(2, 3, 80, 7, generator=g, requires_grad=True).softmax(-1)
        with patch('torch.load', side_effect=AssertionError('No rater data')):
            mix = build(p, t, 'mix')
            self.assertFalse(mix.requires_grad)
            torch.testing.assert_close(mix, torch.cat([p, t]).mean(0))
            torch.testing.assert_close(build(p, t, 'mask'), p.mean(0), atol=0, rtol=0)
            torch.testing.assert_close(build(t, p, 'mix'), mix)

    def test_allowed(self):
        g = torch.Generator().manual_seed(1)
        b = dict(t=torch.tensor([[[0.], [2.], [1.], [1.]]]), a=torch.ones(1,4,5),
                 v=torch.zeros(1,4,3), umask=torch.tensor([[True,True,False,True]]))
        b['physical_available'] = torch.tensor([[[False,True,False],[True,True,False],
                                                 [True,True,True],[True,False,False]]])
        state = torch.random.get_rng_state()
        out, n, d = mask_input(b, 'a', g, 1.)
        self.assertEqual((n, d), (1, 1))
        self.assertEqual(out['a'][0,:,0].tolist(), [1,0,1,1])
        self.assertEqual(out['physical_available'][0,:,1].tolist(), [True,False,True,False])
        self.assertTrue(b['a'].all() and b['physical_available'][0,1,1])
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        del b['physical_available']
        out, n, d = mask_input(b, 'a', g, 1.)
        self.assertEqual((n, d), (2, 2))
        self.assertEqual(out['a'][0,:,0].tolist(), [1,0,1,0])

    def test_overlap(self):
        y = torch.tensor([0,1,0])
        p = torch.tensor([[.4,.6],[.1,.9],[.7,.3]]).expand(3,3,2)
        t = torch.tensor([[.8,.2],[.5,.5],[.1,.9]]).expand(3,3,2)
        r = evaluate('demo','test',y,p,t)[2]
        self.assertEqual((r['fixed'], r['lost'], r['rescued'], r['lost_unanimous']), (1,1,1,1))

    def test_causal_mask(self):
        model = run.O2('m3ed').eval()
        b = dict(t=torch.randn(1,4,768), a=torch.randn(1,4,1024), v=torch.randn(1,4,342),
                 umask=torch.ones(1,4,dtype=torch.bool), qmask=torch.eye(2).repeat(1,2,1))
        masked, _, _ = mask_input(b,'a',torch.Generator(),1.)
        z = model(masked)
        new = dict(masked)
        new['t'] = masked['t'].clone()
        new['t'][:,2:] *= -100
        torch.testing.assert_close(z[:,:2], model(new)[:,:2], rtol=1e-5, atol=1e-6)
        z.square().mean().backward()
        self.assertTrue(all(x.grad is not None and x.grad.isfinite().all() for x in model.parameters()))
        self.assertTrue(model.classifier.weight.grad.abs().sum() > 0)

    def test_teacher_view(self):
        from css import tv_only
        b = dict(t=torch.ones(1,2,1), a=torch.randn(1,2,3),
                 physical_available=torch.ones(1,2,3,dtype=torch.bool))
        masked = tv_only(b)
        self.assertTrue(b['a'].any() and b['physical_available'].all())
        self.assertFalse(masked['a'].any() or masked['physical_available'][...,1].any())
        self.assertTrue(masked['physical_available'][...,[0,2]].all())
        self.assertTrue(torch.equal(masked['t'], b['t']))

    def test_target_factors(self):
        from factor import combine
        mass = torch.tensor([[.3,.5,.2],[.85,.1,.05]],requires_grad=True)
        rivals = torch.tensor([[.24,.7,.06],[.1,.45,.45]],requires_grad=True)
        y = torch.tensor([1,0])
        with patch('torch.load', side_effect=AssertionError('unexpected target or rater cache')):
            out = combine(mass, rivals, y)
            self.assertFalse(out.requires_grad)
            torch.testing.assert_close(out, torch.tensor([[.4,.5,.1],[.85,.075,.075]]))
            torch.testing.assert_close(combine(rivals, rivals, y), rivals)
            self.assertTrue(torch.equal(out[torch.arange(2),y], mass[torch.arange(2),y]))
            with self.assertRaises(AssertionError):
                combine(mass, torch.nn.functional.one_hot(y,3).float(), y)

    def test_dialogue_resampling(self):
        from audit import bootstrap
        import numpy as np
        from sklearn.metrics import f1_score
        y = np.array([0, 0, 1, 2])
        pred = np.array([[0, 1, 1, 1], [0, 0, 0, 2], [1, 1, 0, 2]])
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        values = bootstrap(y, pred, [1, 3], 3, weights)
        for index, w in enumerate(weights):
            ids = np.repeat(np.arange(4), [w[0], w[1], w[1], w[1]])
            expected = 100*np.mean([f1_score(y[ids], row[ids], average='weighted',
                                             zero_division=0) for row in pred])
            self.assertAlmostEqual(values[index], expected)
