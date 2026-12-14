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
        parts[split] = {k: v['Dialog'] for movie in movies for k,v in data[movie].items()}
    assert len(set().union(*parts.values())) == sum(map(len,parts.values())) == 990
    assert [sum(map(len,p.values())) for p in parts.values()] == [17427,2821,4201]
    return parts


def load(root, path):
    hashes = json.loads(Path(__file__).with_name('features.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes.get(path.name):
        raise ValueError('Unknown M3ED feature file')
    with path.open('rb') as f:
        utterances, speakers, y, t, a, v, _, *ids = pickle.load(f, encoding='latin1')
    parts = labels(root)
    assert len(ids) == 3
    result = {}
    for split,keys in zip(SPLITS,ids):
        assert len(keys)==len(set(keys)) and set(keys)==set(parts[split]), split
        result[split] = {}
        for k in sorted(keys):
            dialog = parts[split][k]
            rows = list(dialog.values())
            assert list(utterances[k]) == [r['Speaker']+'_'+uid for uid,r in dialog.items()]
            assert list(speakers[k]) == [r['Speaker'] for r in rows]
            assert list(y[k]) == [LABELS.index(r['EmoAnnotation']['final_main_emo']) for r in rows]
            h = [torch.tensor(np.asarray(x[k]),dtype=torch.float32) for x in (t,a,v)]
            for x,width in zip(h,(768,1582 if path.name.startswith('AIS10') else 1024,342)):
                assert x.shape == (len(rows),width) and torch.isfinite(x).all()
            sp = torch.tensor([[s=='A',s=='B'] for s in speakers[k]],dtype=torch.float32)
            result[split][k] = (*h,sp,torch.tensor(y[k],dtype=torch.long))
    return result


def batches(rows, device, shuffle=False, batch_size=32):
    keys = list(rows)
    if shuffle:
        random.shuffle(keys)
    for i in range(0,len(keys),batch_size):
        ids = keys[i:i+batch_size]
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


def mixed_kd(z, y, q, mask, weight):
    if not 0 <= weight <= 1:
        raise ValueError('KD weight must be between zero and one')
    kd = pure_kd(z,q,mask)
    if weight == 1:
        return kd
    return (1-weight)*F.cross_entropy(z[mask],y[mask]) + weight*kd


def fit(data, target, seed, device, epochs, folder, *, lr=6.25e-5, dropout=.4, batch_size=32, evaluate_test=True, kd_weight=1., epoch_hook=None):
    random.seed(seed)
    torch.manual_seed(seed)
    audio_width = next(iter(data['train'].values()))[1].shape[1]
    net = O2('m3ed_is10' if audio_width == 1582 else 'm3ed').to(device)
    for name, module in net.named_modules():
        if isinstance(module, torch.nn.Dropout) and not name.endswith('attention_dropout'):
            module.p = dropout
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best = -1
    history = []
    for epoch in range(1,epochs+1):
        net.train()
        for keys,b in batches(data['train'],device,True,batch_size):
            opt.zero_grad(set_to_none=True)
            z = net(b)
            mask = b['umask']
            if target is None:
                loss = F.cross_entropy(z[mask],b['y'][mask])
            else:
                q = pad_sequence([target[k].transpose(0,1) for k in keys],batch_first=True)
                loss = mixed_kd(z,b['y'],q.permute(2,0,1,3).to(device),mask,kd_weight)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        metrics = score(net,data['val'],device)
        history.append(metrics)
        if epoch_hook is not None:
            epoch_hook(net,epoch)
        print(folder,epoch,metrics['wf1'],flush=True)
        if metrics['wf1']>best:
            best,selected = metrics['wf1'],epoch
            torch.save(net.state_dict(),folder/'best.pt')
    net.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True),strict=True)
    assert score(net,data['val'],device)['wf1']==best
    report = dict(seed=seed,selection='val_wf1',epoch=selected,val=history)
    if evaluate_test:
        report['test'] = score(net,data['test'],device)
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
    config = dict(pickle=args.pickle.name,sha256=hashlib.sha256(args.pickle.read_bytes()).hexdigest(),
                  torch=torch.__version__,cuda=torch.version.cuda,seeds=SEEDS,epochs=50,lr=6.25e-5,
                  batch_size=32,wd=1e-4,optimizer='AdamW',scheduler='cosine',dropout=.4,
                  selection='val_wf1',temperature=1.,kd_weight=1.,labels=LABELS)
    (args.output/'config.json').write_text(json.dumps(config,indent=2))
    print(config,flush=True)
    teachers = []
    for stage in ['ce','kd']:
        target = None if stage=='ce' else cache(teachers,data['train'],device)
        for seed in SEEDS:
            folder = args.output/f'{stage}_{seed}'
            folder.mkdir()
            net = fit(data,target,seed,device,50,folder)
            if stage=='ce':
                teachers.append(net)
