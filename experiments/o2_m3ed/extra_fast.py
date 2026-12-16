"""Synchronization-reduced Ada2I with identical per-parameter noise draws."""
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import extra


@torch.no_grad()
def apply_modulation(net, ratio):
    params = net.net.get_encoder_params()
    gradients = []
    for m in net.modalities:
        coeff = torch.where(ratio[m] > 1, 1 - torch.tanh(net.alpha * F.relu(ratio[m])), 1.)
        for p in params[m]:
            p.grad = p.grad * coeff
            gradients.append(p.grad)
    if net.args.normalize:
        # Group host transfers, retaining Python float + 1e-8 and native noise generation order.
        stds = torch.stack([g.std() for g in gradients]).tolist()
        for grad, std in zip(gradients, stds):
            grad += torch.zeros_like(grad).normal_(0, std + 1e-8)


def fast_forward(net, data):
    out, unimodal, amn_loss = net.net(data)
    weights = net.net.get_fusion_weight()
    with torch.no_grad():
        scores, prob_m = {}, {}
        for m in net.modalities:
            logits = unimodal[m] @ weights[m]['weight'].T + weights[m]['bias']
            prob_m[m] = logits.log_softmax(1)
            predicted = logits.softmax(1).gather(1, data['label_tensor'][:, None])
            # Keep left-associative summation as in the reference implementation.
            scores[m] = sum(predicted[:, 0].unbind())
        minimum = torch.stack(list(scores.values())).min()
        ratio = {m: scores[m] / minimum for m in net.modalities}
    return out.log_softmax(1), amn_loss, prob_m, ratio


original_build = extra.build


def fast_build(name, seed):
    model, args = original_build(name, seed)
    model.forward = fast_forward.__get__(model)
    model.apply_modulation = apply_modulation.__get__(model)
    return model, args


def step(model, batch, optimizer, state):
    torch.cuda.set_rng_state(state)
    torch.cuda.synchronize()
    started = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    z, y, aux, ratio = extra.forward(model, 'ada2i', batch)
    loss = F.nll_loss(z, y) + aux
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., 2., error_if_nonfinite=True)
    model.apply_modulation(ratio)
    optimizer.step()
    torch.cuda.synchronize()
    spent = time.perf_counter() - started
    return [z.detach(), loss.detach(), *ratio.values(), torch.cuda.get_rng_state()], spent


def benchmark(data):
    torch.manual_seed(123)
    ref, args = original_build('ada2i', 123)
    fast = copy.deepcopy(ref)
    fast.forward = fast_forward.__get__(fast)
    fast.apply_modulation = apply_modulation.__get__(fast)
    opts = [torch.optim.Adam(m.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            for m in (ref, fast)]
    rows = []
    for i, (_, batch) in enumerate(extra.batches(data['train'], 'cuda', False, 10)):
        state = torch.cuda.get_rng_state()
        a, t1 = step(ref, batch, opts[0], state)
        b, t2 = step(fast, batch, opts[1], state)
        assert all(torch.equal(x, y) for x, y in zip(a, b)), (i, 'outputs, ratios or RNG')
        assert all(torch.equal(x.grad, y.grad) for x, y in zip(ref.parameters(), fast.parameters())
                   if x.grad is not None), (i, 'gradients')
        assert all(torch.equal(x, y) for x, y in zip(ref.parameters(), fast.parameters())), (i, 'parameters')
        rows.append(dict(batch=i, reference=t1, optimized=t2, bitwise_equal=True))
        print(rows[-1], flush=True)
        if i == 7:
            break
    Path('fast_audit.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    data = extra.load(extra.ROOT, extra.PICKLE)
    if sys.argv[1] == 'benchmark':
        benchmark(data)
    else:
        assert len(json.loads(Path('fast_audit.json').read_text())) == 8
        extra.build = fast_build
        extra.run('ada2i', int(sys.argv[1]), data, Path('fast'))
