import unittest
import torch
from dialogue_mixer.model import MixerConfig, build_model


class StageTests(unittest.TestCase):
    def test_stages(self):
        torch.set_num_threads(1)
        for stage in ('S0', 'S1', 'S2', 'S3'):
            c = MixerConfig(dataset='iemocap', block_order='O2', m_stage=stage,
                            modality_mixing='static', temporal_upgrade=True,
                            auxiliary_entropy=False, auxiliary_supervision=False,
                            fusion_mode='concat', classifier_head='linear', modality_dropout=0.)
            torch.manual_seed(0)
            model = build_model(c).eval()
            if stage == 'S0':
                initial = {k:v.clone() for k,v in model.state_dict().items()}
                batch = {m: torch.randn(1,6,d) for m,d in c.input_dims.items()}
                batch['v'][:,1] = 0
                batch.update(umask=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool),
                             qmask=torch.eye(2).repeat(3,1).unsqueeze(0))
                routes = model(batch)['routes'].detach()
            for k,v in model.state_dict().items():
                self.assertTrue(torch.equal(initial[k],v))
            expected = routes.clone()
            if stage in ('S1','S3'):
                expected[int(stage=='S1')].zero_()
            elif stage == 'S2':
                expected[1,...,0,2] = expected[1,...,2,0] = 0
            out = model(batch)
            self.assertTrue(torch.equal(out['routes'],expected))
            self.assertEqual(out['hidden'][0,1,2].count_nonzero(),0)
            self.assertEqual(out['hidden'][0,5].count_nonzero(),0)
            model.train()
            model(batch)['logits'].square().mean().backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            if stage == 'S2':
                grad=model.blocks[1].modality.mixer.weight.grad
                self.assertEqual(grad.count_nonzero(),7)
                self.assertEqual(grad[0,2].abs()+grad[2,0].abs(),0)
            torch.optim.SGD(model.parameters(),lr=.01).step()
            for block in model.blocks:
                if hasattr(block.modality,'mixer'):
                    self.assertTrue(block.modality.mixer.weight.grad.abs().sum()>0)

    def test_guard(self):
        with self.assertRaises(ValueError):
            MixerConfig(dataset='iemocap',m_stage='S2')
