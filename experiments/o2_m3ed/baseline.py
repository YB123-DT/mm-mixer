"""Adapt the archived causal CSS, SDT, CDCP models to M3ED feature set 4."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .run import load, score, SEEDS


class Native(nn.Module):
    def __init__(self, name, src):
        super().__init__()
        sys.path.insert(0, str(src.resolve()))
        self.lib = importlib.import_module('model')
        self.name = name
        args = dict(n_classes=7, hidden_dim=1024, n_speakers=2, dropout=.5)
        # The dataset flag selects the archived MELD architecture, not its data.
        dims = ('MELD', 4 if name=='css' else 8, 768, 342, 1024, 8)
        if name=='cdcp':
            cfg = SimpleNamespace(hidden_dim=1024, steps=5, thera_hidden_dim=128,
                                  MOE_depth=3, causal_context=True)
            self.net = self.lib.CDCP(cfg, *dims, **args)
        else:
            extra = (16,4) if name=='css' else ()
            self.net = self.lib.Transformer_Based_Model(*dims,*extra,causal_context=True,**args)
        self.nll = self.lib.MaskedNLLLoss()
        if name!='cdcp':
            self.kl = self.lib.MaskedKLDivLoss()
        if name=='css':
            self.pgm = self.lib.PGM(self.nll,self.kl)
            modules = ('shared_transformer textf_input acouf_input visuf_input text_to_audio '
                       'text_to_vision bias_gate_audio bias_gate_vision t_t a_a v_v t_t_gate '
                       't_gate a_a_gate a_gate v_v_gate v_gate features_reduce_t features_reduce_a '
                       'features_reduce_v').split()
            self.shared = [p for key in modules for p in getattr(self.net,key).parameters()]

    def forward(self,b):
        mask = b['umask'].float()
        x = [b[k].transpose(0,1).contiguous() for k in 'tva']
        o = self.net(*x,mask,b['qmask'],mask.sum(1).int().tolist())
        if not self.training:
            return o[3]
        y = b['y'].clamp_min(0).flatten()
        if self.name=='css':
            return self.pgm(o,y,mask,self.shared)[0]
        nll = [self.nll(t.reshape(-1,7),y,mask) for t in o[:4]]
        if self.name=='cdcp':
            return sum(w*nll[j] for j,w in zip((3,0,1,2),(.6,.7,.8,1.))) + .4*o[9]
        # Exclude padded targets before KL. A masked zero target has undefined log gradient.
        valid = mask.bool()
        return nll[3]+sum(nll[:3])+sum(torch.nn.functional.kl_div(
            z[valid],o[8][valid],reduction='batchmean') for z in o[5:8])


def batches(rows,bs):
    keys = list(rows)
    random.shuffle(keys)
    for i in range(0,len(keys),bs):
        batch = {k:nn.utils.rnn.pad_sequence(c,batch_first=True,padding_value=-1 if k=='y' else 0)
                 for k,c in zip(('t','a','v','qmask','y'),zip(*(rows[k] for k in keys[i:i+bs])))}
        batch['umask'] = batch['y']>=0
        yield batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name',choices=['sdt','css','cdcp'])
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('pickle',type=Path)
    parser.add_argument('output',type=Path)
    a = parser.parse_args()
    assert a.pickle.name.startswith('Asent_wav2vec_zh2chmed2e5last-') and 'cls_robert' in a.pickle.name
    data = load(a.pickle.parent,a.pickle)
    src = Path('native')/a.name
    epochs,bs = dict(sdt=(50,8),css=(100,32),cdcp=(30,16))[a.name]
    a.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    net = Native(a.name,src).cuda()
    opt = torch.optim.Adam(net.parameters(),lr=5e-6,weight_decay=1e-5)
    cfg = dict(name=a.name,seed=a.seed,epochs=epochs,batch=bs,lr=5e-6,wd=1e-5,
               dataset='M3ED',feature=a.pickle.name,template='MELD',causal=True,
               parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
               hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.glob('*.py')})
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2))
    print(cfg,flush=True)
    train = {k:tuple(x.cuda() for x in row) for k,row in data['train'].items()}
    best,history = -1,[]
    for epoch in range(1,epochs+1):
        net.train()
        for b in batches(train,bs):
            opt.zero_grad(set_to_none=True)
            loss = net(b)
            assert torch.isfinite(loss)
            loss.backward()
            if epoch==1 and a.name=='sdt':
                assert torch.isfinite(net.net.all_output_layer.weight.grad).all()
            opt.step()
        val = score(net,data['val'],'cuda')
        history.append(val)
        print(epoch,val['wf1'],torch.cuda.max_memory_allocated()//2**20,flush=True)
        if val['wf1']>best:
            selected,best = epoch,val['wf1']
            torch.save(net.state_dict(),a.output/'best.pt')
    net.load_state_dict(torch.load(a.output/'best.pt',map_location='cpu',weights_only=True),strict=True)
    assert score(net,data['val'],'cuda')['wf1']==best
    report = dict(seed=a.seed,selection='val_wf1',epoch=selected,val=history,
                  test=score(net,data['test'],'cuda'))
    (a.output/'metrics.json').write_text(json.dumps(report,indent=2))
    print(report['test'],flush=True)


if __name__=='__main__':
    main()
