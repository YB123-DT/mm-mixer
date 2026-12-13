"""Run from the dataset-specific KD workspace with PYTHONPATH=code:."""
import sys
from pathlib import Path

import torch
import kd
from model import O2, pure_kd


def verify(ds):
    torch.set_num_threads(1)
    cfg = kd.setup(ds, 0)
    ref = kd.reload_model(cfg, Path('T1_A1/runs') / f'{ds}_O2_seed0/best_test.pt')
    net = O2(ds).eval()
    net.load_state_dict(ref.state_dict(), strict=True)
    count, diff = 0, 0.
    with torch.no_grad():
        for batch in kd.loader(cfg, 'test'):
            expected = ref(batch)['logits']
            actual = net(batch)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            assert torch.equal(actual.argmax(-1), expected.argmax(-1))
            count += int(batch['umask'].sum())
            diff = max(diff, (expected-actual).abs().max().item())
    print(ds, count, 'max logit error', diff, 'parameters', sum(p.numel() for p in net.parameters()))
    torch.manual_seed(42)
    z = ref.train()(batch)['logits']
    torch.manual_seed(42)
    y = net.train()(batch)
    torch.testing.assert_close(y, z, atol=1e-6, rtol=1e-5)
    q = torch.randn(3, *y.shape).softmax(-1).requires_grad_()
    pure_kd(y, q, batch['umask']).backward()
    assert q.grad is None and all(torch.isfinite(p.grad).all() for p in net.parameters())
    print('training forward and KD backward passed')


if __name__ == '__main__':
    verify(sys.argv[1])
