"""Adapt archived causal graph models to M3ED f4 and select by validation WF1."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from experiments.o2_m3ed.run import batches, load, LABELS

ARCH = {
    'MMGCN': ('MMGCN', 60, 16, .001, 0.),
    'MM-DFN': ('MM-DFN/code', 30, 32, .0005, .0001),
    'M3Net': ('M3NET', 15, 16, .0001, .00003),
}


def setup(name):
    import model
    options = dict(D_m=768, D_m_a=1024, D_m_v=342, D_p=150, D_e=100, D_h=100,
                   D_a=100, n_speakers=2, max_seq_len=200, window_past=10,
                   window_future=0, n_classes=7, context_attention='general',
                   dropout=.4, alpha=.2, causal_history=True, dataset='MELD',
                   graph_construct='direct', nodal_attention=True, modals='avl')
    if name == 'M3Net':
        net = model.Model('GRU', D_g=1024, graph_hidden_size=512, graph_type='hyper',
                          norm='BN', num_L=3, num_K=3, Deep_GCN_nlayers=4,
                          use_speaker=True, att_type='concat_DHT', **options)
        # MELD skips linear_l because its text width matches the GRU. M3ED needs this projection.
        net.dataset = 'M3ED'
        for letter in 'abcd':
            setattr(net, 'normLN' + letter, torch.nn.LayerNorm(768))
            setattr(net, 'normBN' + letter, torch.nn.BatchNorm1d(768))
        return net, model.FocalLoss()
    options.update(D_g=150, graph_hidden_size=100, att_type='concat_subsequently')
    if name == 'MMGCN':
        return model.DialogueGCNModel('LSTM', graph_type='MMGCN', use_speaker=True,
                                      Deep_GCN_nlayers=4, **options), model.FocalLoss()
    from loss import FocalLoss
    return model.DialogueGNNModel('LSTM', graph_type='GDF', use_speaker=False,
                                  use_crn_speaker=True, reason_flag=True,
                                  speaker_weights='0.5-0.5-1.5', Deep_GCN_nlayers=64,
                                  **options), FocalLoss(gamma=.5)


def forward(net, name, batch, lengths):
    t, a, v, q = [batch[k].transpose(0, 1).contiguous() for k in ('t', 'a', 'v', 'qmask')]
    m = batch['umask'].float()
    if name == 'M3Net':
        t = [t] * 4
    y = batch['y'][batch['umask']]
    out = net(t, q, m, lengths, a, v)[0]
    assert out.shape == (len(y), 7)
    return out, y


@torch.no_grad()
def evaluate(net, name, data, bs):
    net.eval()
    pairs = [forward(net, name, batch, [len(data[k][-1]) for k in keys])
             for keys, batch in batches(data, 'cuda', batch_size=bs)]
    preds = torch.cat([p.argmax(1) for p, y in pairs]).cpu().numpy()
    y = torch.cat([y for p, y in pairs]).cpu().numpy()
    return dict(wf1=f1_score(y, preds, average='weighted')*100,
                acc=float((y == preds).mean()*100), n=len(preds),
                class_f1=(f1_score(y, preds, labels=range(7), average=None, zero_division=0)*100).tolist())


def train(name, seed, out, data, config):
    _, epochs, bs, lr, wd = ARCH[name]
    out.mkdir(parents=True, exist_ok=False)
    (out/'config.json').write_text(json.dumps(dict(config, seed=seed, epochs=epochs,
                                                    batch_size=bs, lr=lr, wd=wd), indent=2))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net, criterion = setup(name)
    net.cuda()
    if name != "M3Net":
        from graphs_fast import accelerate
        accelerate(net)
        if name == "MM-DFN":
            from graphs_fast import accelerate_dfn
            accelerate_dfn(net)
    optim = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    best = -1
    print(name, seed, sum(p.numel() for p in net.parameters()), flush=True)
    history = []
    for epoch in range(1, epochs+1):
        start = time.time()
        net.train()
        for i, (keys, batch) in enumerate(batches(data['train'], 'cuda', shuffle=True, batch_size=bs)):
            optim.zero_grad(set_to_none=True)
            pred, y = forward(net, name, batch, [len(data['train'][k][-1]) for k in keys])
            loss = criterion(pred, y)
            loss.backward()
            if not i:
                assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            optim.step()
            if i == 0 and epoch == 1:
                print('first batch', loss.item(), torch.cuda.max_memory_allocated(), flush=True)
        assert torch.isfinite(loss)
        val = evaluate(net, name, data['val'], bs)
        assert val['n'] == 2821
        if val['wf1'] > best:
            best, selected = val['wf1'], epoch
            weights = {k: v.cpu().clone() for k,v in net.state_dict().items()}
        history.append(val)
        print(name, seed, epoch, val['wf1'], round(time.time()-start, 2),
              torch.cuda.max_memory_allocated(), flush=True)
    torch.save(weights, out/'best.pt')
    net.load_state_dict(torch.load(out/'best.pt', map_location='cpu', weights_only=True))
    assert evaluate(net, name, data['val'], bs)['wf1'] == best
    test = evaluate(net, name, data['test'], bs)
    assert test['n'] == 4201
    print(test, flush=True)
    (out/'metrics.json').write_text(json.dumps(dict(seed=seed, epoch=selected, val_wf1=best,
                                                   history=history, **test), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', choices=ARCH)
    p.add_argument('seeds', nargs='+', type=int)
    p.add_argument('--output', default='results')
    args = p.parse_args()
    source = Path(ARCH[args.model][0]).resolve()
    sys.path.insert(0, str(source))
    root = Path('/data2/yb/datasets/M3ED/official')
    path, = root.glob('Asent_wav2vec_zh2chmed2e5last*Lsent_cls*.pkl')
    data = load(root, path)
    config = dict(name=args.model, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  pickle=path.name, gpu=os.environ['CUDA_VISIBLE_DEVICES'], torch=torch.__version__,
                  selection='val_wf1', labels=LABELS, causal=True, hashes={
                      x.name: hashlib.sha256(x.read_bytes()).hexdigest()
                      for x in [*source.glob('*.py'), Path(__file__)]})
    for seed in args.seeds:
        train(args.model, seed, Path(args.output)/f'{args.model}_{seed}', data, config)
