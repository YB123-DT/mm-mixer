"""M3ED main-emotion O2 and pure three-teacher distillation."""
import argparse
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.o2_architecture.model import O2, pure_kd

LABELS = 'Happy Neutral Sad Disgust Anger Fear Surprise'.split()
SEEDS = (0, 1, 42)
SPLITS = ('train', 'val', 'test')


def labels(root):
    data = json.loads((root/'annotation.json').read_text())
    parts = {}
    for split in SPLITS:
        movies = (root/f'movie_list_{split}.txt').read_text().split()
        parts[split] = {k: list(v['Dialog'].values()) for movie in movies for k,v in data[movie].items()}
    assert len(set().union(*parts.values())) == sum(map(len,parts.values())) == 990
    assert [sum(map(len,p.values())) for p in parts.values()] == [17427,2821,4201]
    return parts


def load(root, path):
    if hashlib.md5(path.read_bytes()).hexdigest() != 'c55b9cb70ga5035d326fe6ef319680c9':
        raise ValueError('Expected official mean-pooled RoBERTa/wav2vec/AffectDenseFace pickle')
    with path.open('rb') as f:
        _, speakers, y, t, a, v, _, *ids = pickle.load(f, encoding='latin1')
    parts = labels(root)
    assert len(ids) == 3
    result = {}
    for split,keys in zip(SPLITS,ids):
        assert len(keys)==len(set(keys)) and set(keys)==set(parts[split])
        result[split] = {}
        for k in sorted(keys):
            rows = parts[split][k]
            assert list(speakers[k]) == [r['Speaker'] for r in rows]
            assert list(y[k]) == [LABELS.index(r['EmoAnnotation']['final_main_emo']) for r in rows]
            h = [torch.tensor(np.asarray(x[k]),dtype=torch.float32) for x in (t,a,v)]
            for x,width in zip(h,(768,1024,342)):
                assert x.shape == (len(rows),width) and torch.isfinite(x).all()
            sp = torch.tensor([[s=='A',s=='B'] for s in speakers[k]],dtype=torch.float32)
            result[split][k] = (*h,sp,torch.tensor(y[k],dtype=torch.long))
    return result


def batches(rows, device, shuffle=False):
    keys = list(rows)
    if shuffle:
        random.shuffle(keys)
    for i in range(0,len(keys),32):
        ids = keys[i:i+32]
        cols = zip(*(rows[k] for k in ids))
        batch = {k:pad_sequence(c,batch_first=True,padding_value=-1 if k=='y' else 0).to(device)
                 for k,c in zip(('t','a','v','qmask','y'),cols)}
        batch['umask'] = batch['y'] >= 0
        yield ids,batch


@torch.no_grad()
def score(net, rows, device):
    net.eval()
    pred, true = [], []
    for _,b in batches(rows,device):
        mask = b['umask']
        pred.extend(net(b)[mask].argmax(-1).tolist())
        true.extend(b['y'][mask].tolist())
    return dict(wf1=100*f1_score(true,pred,average='weighted'),acc=100*np.mean(np.equal(pred,true)),
                class_f1=(100*f1_score(true,pred,labels=range(7),average=None,zero_division=0)).tolist())


@torch.no_grad()
def cache(teachers, rows, device):
    out = {}
    for keys,b in batches(rows,device):
        p = torch.stack([net.eval()(b).softmax(-1) for net in teachers])
        for j,k in enumerate(keys):
            out[k] = p[:,j,b['umask'][j]].cpu()
    return out


def fit(data, target, seed, device, epochs, folder):
    random.seed(seed)
    torch.manual_seed(seed)
    net = O2('m3ed').to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=6.25e-5,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best = -1
    history = []
    for epoch in range(1,epochs+1):
        net.train()
        for keys,b in batches(data['train'],device,True):
            opt.zero_grad(set_to_none=True)
            z = net(b)
            mask = b['umask']
            if target is None:
                loss = F.cross_entropy(z[mask],b['y'][mask])
            else:
                q = pad_sequence([target[k].transpose(0,1) for k in keys],batch_first=True)
                loss = pure_kd(z,q.permute(2,0,1,3).to(device),mask)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        metrics = score(net,data['val'],device)
        history.append(metrics)
        print(folder,epoch,metrics['wf1'],flush=True)
        if metrics['wf1']>best:
            best,selected = metrics['wf1'],epoch
            torch.save(net.state_dict(),folder/'best.pt')
    net.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True),strict=True)
    assert score(net,data['val'],device)['wf1']==best
    report = dict(seed=seed,selection='val_wf1',epoch=selected,val=history,test=score(net,data['test'],device))
    (folder/'metrics.json').write_text(json.dumps(report,indent=2))
    return net.eval()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pickle',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    data = load(args.pickle.parent,args.pickle)
    args.output.mkdir(parents=True,exist_ok=False)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    teachers = []
    for stage in ['ce','kd']:
        target = None if stage=='ce' else cache(teachers,data['train'],device)
        for seed in SEEDS:
            folder = args.output/f'{stage}_{seed}'
            folder.mkdir()
            net = fit(data,target,seed,device,50,folder)
            if stage=='ce':
                teachers.append(net)
