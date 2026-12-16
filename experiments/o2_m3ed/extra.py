"""Causal DialogueRNN and Ada2I adapters for M3ED f4; run from frozen workspace."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
from experiments.o2_m3ed.run import load, batches, LABELS

ROOT = Path('/data2/yb/datasets/M3ED/official')
PICKLE = ROOT / 'Asent_wav2vec_zh2chmed2e5last-Vsent_avg_affectdenseface-Lsent_cls_robert_wwm_base_chinese4chmed.pkl'


def build(name, seed):
    sys.path.insert(0, str(Path('native', name).resolve()))
    if name == 'dialoguernn':
        from model import BiModel, DialogueRNNCell
        # Equivalent batched indexing avoids one GPU synchronization per utterance.
        def select(self, x, indices):
            return x[torch.arange(x.shape[0], device=x.device), indices]
        DialogueRNNCell._select_parties = select
        net = BiModel(768+1024+342, 150, 150, 100, 100, n_classes=7,
                      listener_state=False, context_attention='general', dropout_rec=.1,
                      dropout=.1, causal_history=True).cuda()
        args = dict(batch_size=30, epochs=100, learning_rate=.0005, weight_decay=1e-5,
                    optimizer='adam', dropout=.1, dropout_rec=.1, causal_history=True)
        return net, argparse.Namespace(**args)
    from train import get_argurment, Ada2I
    sys.argv = ['train.py', '--dataset=meld', '--hidden_dim=200', '--learning_rate=.00013',
                '--alpha=.42', '--beta=.55', '--tensor_rank=6', '--start_mod=4',
                '--mmcosine', '--modulation', '--normalize', '--modalities=atv',
                '--batch_size=10', '--epochs=50', '--early_stopping=20',
                '--mmt_nlayers=2', '--causal-history', '--seed='+str(seed)]
    args = get_argurment()
    args.embedding_dim['meld'] = dict(a=1024, t=768, v=342)
    args.dataset_label_dict['meld'] = dict(zip(LABELS, range(7)))
    args.dataset_num_speakers['meld'] = 2
    return Ada2I(args).cuda(), args


def forward(net, name, b):
    m = b['umask']
    y = b['y'][m]
    if name == 'dialoguernn':
        x = torch.cat([b[k] for k in 'tav'], -1)
        z = net(x.transpose(0, 1), b['qmask'].transpose(0, 1), m.float())[0].transpose(0, 1)[m]
        return z, y, 0, None
    inp = dict(length=m.sum(1), tensor={k:b[k] for k in 'atv'},
               speaker_tensor=b['qmask'].argmax(2), label_tensor=y)
    if not net.training:
        return net.net(inp)[0].log_softmax(-1), y, 0, None
    z, aux, _, ratio = net(inp)
    return z, y, aux, ratio


@torch.no_grad()
def evaluate(net, name, rows, bs):
    net.eval()
    ys, preds, loss = [], [], 0.
    for _, b in batches(rows, 'cuda', False, bs):
        z, y, _, _ = forward(net, name, b)
        loss += F.nll_loss(z, y).item()
        ys.extend(y.tolist())
        preds.extend(z.argmax(1).tolist())
    assert np.isfinite(loss)
    return dict(wf1=100*f1_score(ys, preds, average='weighted'),
                acc=100*np.mean(np.equal(ys, preds)), loss=loss,
                class_f1=(100*f1_score(ys, preds, average=None, labels=range(7), zero_division=0)).tolist(),
                n=len(ys))


def run(name, seed, data, output):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    net, args = build(name, seed)
    out = output / f'{name}_{seed}'
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(dataset='M3ED', feature=PICKLE.name, sha256=hashlib.sha256(PICKLE.read_bytes()).hexdigest(),
                seed=seed, name=name, selection='val_wf1', speaker_count=2, labels=LABELS, args=vars(args),
                torch=torch.__version__, parameters=sum(p.numel() for p in net.parameters()))
    (out/'config.json').write_text(json.dumps(meta, indent=2))
    assert args.optimizer == 'adam'
    opt = torch.optim.Adam(net.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min')
    best, history = -1, []
    bs = args.batch_size
    for epoch in range(1, args.epochs+1):
        start = time.time()
        net.train()
        for _, b in batches(data['train'], 'cuda', True, bs):
            opt.zero_grad(set_to_none=True)
            z, y, aux, ratio = forward(net, name, b)
            loss = F.nll_loss(z, y) + aux
            if not torch.isfinite(loss):
                raise ValueError('nonfinite train loss')
            loss.backward()
            if name == 'ada2i':
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_norm_max, args.grad_norm, error_if_nonfinite=True)
                if args.start_mod <= epoch <= args.end_mod:
                    net.apply_modulation(ratio)
            opt.step()
        val = evaluate(net, name, data['val'], bs)
        if name == 'ada2i':
            scheduler.step(val['loss'])
        history.append(val)
        if val['wf1'] > best:
            best, selected = val['wf1'], epoch
            torch.save(net.state_dict(), out/'best.pt')
        print(name, seed, epoch, round(val['wf1'], 4), round(time.time()-start, 2),
              torch.cuda.max_memory_allocated()//2**20, flush=True)
        if name == 'ada2i' and epoch-selected >= args.early_stopping:
            break
    net.load_state_dict(torch.load(out/'best.pt', weights_only=True))
    assert evaluate(net, name, data['val'], bs)['wf1'] == best
    test = evaluate(net, name, data['test'], bs)
    assert test['n'] == 4201
    row = dict(seed=seed, epoch=selected, val_wf1=best, **test)
    (out/'metrics.json').write_text(json.dumps(dict(**row, history=history), indent=2))
    print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=['dialoguernn', 'ada2i'])
    parser.add_argument('output', type=Path)
    parser.add_argument('seeds', type=int, nargs='+')
    cli = parser.parse_args()
    data = load(ROOT, PICKLE)
    for seed in cli.seeds:
        run(cli.name, seed, data, cli.output)
