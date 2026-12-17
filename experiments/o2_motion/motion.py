"""Distill within-speaker changes in odds for the current label and rival."""
import sys
import torch
from torch.nn import functional as F


def motion(z, y, valid, speaker, teachers):
    # teachers [B,L,K,C], student [B,L,C]. Work only on valid pairs.
    b, t = valid.nonzero(as_tuple=True)
    time = torch.arange(valid.size(1), device=z.device)
    same = speaker.argmax(-1)
    eligible = valid[b] & (same[b] == same[b, t, None]) & (time < t[:, None])
    prev = torch.where(eligible, time, -1).amax(-1)
    keep = prev >= 0
    b, t, prev = b[keep], t[keep], prev[keep]
    now = teachers[b, t].detach()
    past = teachers[b, prev].detach()
    label = y[b, t]
    rival = now.mean(1).scatter(1, label[:, None], -1).argmax(1)
    ids = torch.stack((label, rival), 1)

    def margin(x):
        a, c = x.gather(1, ids).unbind(1)
        return a - c

    def odds(p):
        selected = p.gather(2, ids[:, None].expand(-1, p.size(1), -1))
        a, c = selected.float().clamp_min(1e-8).log().unbind(-1)
        return a - c

    target = (odds(now) - odds(past)).sigmoid().mean(1)
    delta = margin(z[b, t]) - margin(z[b, prev])
    return F.binary_cross_entropy_with_logits(delta, target, reduction='sum') / max(1, len(b))


def run(seed):
    import kd
    bank = torch.load('iemocap.bank', map_location='cpu', weights_only=False)
    build = kd.train.build_model

    def capture(model, inputs, out):
        if model.training:
            batch = inputs[0]
            rows = [bank[k][0].transpose(1, 2) for k in batch['dialogue_ids']]
            p = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
            out['context'] = (batch['qmask'], p.to(batch['umask'].device))

    def make(config):
        model = build(config)
        model.register_forward_hook(capture)
        return model

    def objective(output, labels, auxiliary_weight, class_weights=None):
        assert class_weights is None
        mask, q = output['target']
        speaker, p = output['context']
        torch.testing.assert_close(p[mask].mean(1), q, rtol=0, atol=1e-6)
        z = output['logits']
        kl = F.kl_div(z[mask].log_softmax(-1), q, reduction='batchmean')
        return {'loss': kl + 0.2 * motion(z, labels, mask, speaker, p)}

    kd.train.build_model = make
    kd.ALPHA = 1.
    kd.distill = objective
    kd.run('train', 'iemocap', seed)


if __name__ == '__main__':
    run(int(sys.argv[1]))
