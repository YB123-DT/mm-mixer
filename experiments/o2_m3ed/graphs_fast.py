"""Vectorized adjacency for the causal three-stream MMGCN and MM-DFN paths."""
from types import MethodType

import torch


def adjacency(self, a, v, l, dia_len, modals, modal_weight=1.):
    assert self.causal_history and sorted(modals) == sorted('avl')
    x = torch.cat((a, v, l))
    x = x / x.square().sum(-1, keepdim=True).sqrt()
    index = torch.arange(len(x), device=x.device)
    pos = index % len(a)
    modality = index // len(a)
    dia = torch.bucketize(pos, torch.as_tensor(dia_len, device=x.device).cumsum(0), right=True)
    within = (dia[:, None] == dia) & (modality[:, None] == modality) & (pos[:, None] >= pos)
    cross = (pos[:, None] == pos) & (modality[:, None] != modality)
    sim = 1 - torch.acos((x @ x.T)*.99999) / torch.pi
    adj = sim * (within.float() + modal_weight * cross.float())
    scale = adj.sum(1).pow(-.5)
    return scale[:, None] * adj * scale


def install(net):
    node = net.graph_model
    with torch.enable_grad():
        generator = torch.Generator(device='cuda').manual_seed(17)
        x = torch.randn(3, 11, 200, generator=generator, device='cuda', requires_grad=True)
        lengths = [1, 6, 4]
        args = (*x.unbind(), lengths, 'avl')
        reference = node.create_big_adj(*args)
        actual = adjacency(node, *args)
        torch.testing.assert_close(actual, reference, atol=3e-6, rtol=2e-5)
        grad = torch.randn(*reference.shape, generator=generator, device='cuda')
        torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0],
                                   torch.autograd.grad(reference, x, grad)[0],
                                   atol=5e-6, rtol=5e-4)
    node.create_big_adj = MethodType(adjacency, node)


def causal_rnn(self, rnn, inputs):
    """Run full forward sequence and reset reverse direction for each individual turn."""
    assert rnn.bidirectional and self.causal_history and not rnn.batch_first
    use_lstm = isinstance(rnn, torch.nn.LSTM)
    op = torch._VF.lstm if use_lstm else torch._VF.gru
    x = inputs
    for layer in range(rnn.num_layers):
        def run(data, suffix):
            w = [getattr(rnn, f'{key}_l{layer}{suffix}')
                 for key in ('weight_ih','weight_hh','bias_ih','bias_hh')]
            h = data.new_zeros(1, data.shape[1], rnn.hidden_size)
            return op(data, (h, h.clone()) if use_lstm else h, w, True, 1, 0.,
                      rnn.training, False, False)[0]
        fwd = run(x, '')
        if layer == rnn.num_layers - 1:
            return torch.cat((fwd, torch.zeros_like(fwd)), dim=-1), None
        reverse = run(x.reshape(1, -1, x.shape[2]), '_reverse').reshape_as(fwd)
        x = torch.nn.functional.dropout(torch.cat((fwd, reverse), -1), rnn.dropout, rnn.training)


def accelerate(net):
    install(net)
    net.train()
    generator = torch.Generator(device='cuda').manual_seed(24)
    for rnn in [net.lstm_l] + ([net.rnn_parties] if hasattr(net, 'rnn_parties') else []):
        dropout, rnn.dropout = rnn.dropout, 0.
        x = torch.randn(8, 3, rnn.input_size, generator=generator, device='cuda', requires_grad=True)
        ref = net._run_history_rnn(rnn, x)[0]
        actual = causal_rnn(net, rnn, x)[0]
        torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                                   torch.autograd.grad(ref.sum(), x)[0],
                                   atol=1e-5, rtol=1e-4)
        rnn.dropout = dropout
    net._run_history_rnn = MethodType(causal_rnn, net)
    net.train()


def batched_dfn(self, text, qmask, mask, lengths, audio, vision, test_label=False):
    """Pack the two speakers and three modalities as independent RNN batch entries."""
    assert not test_label and self.use_crn_speaker and not self.av_using_lstm
    t = self.linear_l(text)
    a = self.linear_a(audio)
    v = self.linear_v(vision)
    context = self._run_history_rnn(self.lstm_l, t)[0]
    streams = torch.stack((a, v, t), dim=2)
    steps, batch, _, width = streams.shape
    speaker = qmask.argmax(-1)
    rank = (qmask.cumsum(0)-1).long().gather(-1, speaker.unsqueeze(-1)).squeeze(-1).clamp_min(0)
    conv = torch.arange(batch, device=t.device).expand(steps, batch)
    indices = (rank*batch+conv)*2+speaker
    real = mask.T.bool()
    positions = indices[real]
    packed = t.new_zeros((steps*batch*2, 3, width))
    packed[positions] = streams[real]
    output = self._run_history_rnn(self.rnn_parties, packed.view(steps, batch*6, width))[0]
    party = output.view(steps*batch*2, 3, width)[indices]
    features = torch.stack((a, v, context), dim=2)
    features = features + party * t.new_tensor(self.speaker_weights).view(1, 1, 3, 1)
    ax, vx, tx = features.transpose(0, 1)[mask.bool()].unbind(1)
    out = self.graph_model(ax, vx, tx, lengths, qmask, False)
    logits = self.smax_fc(torch.relu(self.dropout_(out)))
    return torch.nn.functional.log_softmax(logits, 1), None, None, None, None


@torch.no_grad()
def accelerate_dfn(net):
    net.eval()
    generator = torch.Generator(device='cuda').manual_seed(25)
    lengths = [8, 3, 5]
    mask = torch.arange(8, device='cuda') < torch.tensor(lengths, device='cuda')[:, None]
    spk = torch.randint(2, (8, 3), device='cuda', generator=generator)
    q = torch.nn.functional.one_hot(spk, 2).float() * mask.T[..., None]
    t, a, v = [torch.randn(8, 3, d, generator=generator, device='cuda') for d in (768,1024,342)]
    args = (t, q, mask.float(), lengths, a, v)
    ref = net(*args)[0]
    actual = batched_dfn(net, *args)[0]
    torch.testing.assert_close(actual, ref, atol=5e-5, rtol=2e-5)
    net.forward = MethodType(batched_dfn, net)
    net.train()
