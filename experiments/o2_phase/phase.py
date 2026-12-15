"""Fixed, forward and reversed five-stage probability targets for causal O2."""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from zkd import BASE, ROOT, IE, read, write, digest


def prepare(ds):
    ie = ds == 'iemocap'
    source = BASE / ('O2_KDStage_20261214' if ie else 'O2_KDStageCross_20261214')
    prefix = '' if ie else ds + '_'
    audit = read(source / (prefix + 'audit.json'))
    epochs = [10,20,40,60,100] if ie else [5,10,20,30,50]
    banks, hashes = [], []
    for e in epochs:
        path = source / f'{prefix}logits{e}.pt'
        hashes.append(digest(path))
        assert hashes[-1] == audit[str(e)]['logits_sha256']
        raw = torch.load(path, weights_only=True)
        bank = torch.load(source / f'{prefix or "kd"}{e}.pt', weights_only=True)
        assert list(raw) == list(bank)
        if banks:
            assert list(bank) == list(banks[0])
        for k, (q,y) in bank.items():
            z = raw[k][0] if ie else raw[k]
            assert z.shape == (3,len(y),6 if ie else 7)
            torch.testing.assert_close(q,z.softmax(-1).mean(0))
            assert torch.equal(y, banks[0][k][1] if banks else y)
            if ie:
                assert torch.equal(y,raw[k][1])
        banks.append(bank)
    merged = {k:(torch.stack([b[k][0] for b in banks],1),y) for k,(_,y) in banks[0].items()}
    q = torch.cat([v[0] for v in merged.values()])
    assert len(q) == (5810 if ie else 17427)
    torch.testing.assert_close(q.sum(-1),torch.ones_like(q[...,0]))
    path = ROOT / (ds+'.pt')
    torch.save(merged,path)
    write(path.with_suffix('.json'),dict(cache=digest(path),epochs=epochs,source=str(source),
          logits=hashes,teachers=[0,1,42],alpha=1.,temperature=1.,n=len(q)))
    print(ds,len(q),epochs)


def schedule(group, epochs):
    order = {'P1':[-1]*5,'P2':list(range(5)),'P3':list(reversed(range(5)))}[group]
    return [i for i in order for _ in range(epochs//5)]


def select(q, i):
    return q.mean(1) if i == -1 else q[:,i]


def check():
    q = torch.randn(11,5,7).softmax(-1)
    for n in (50,100):
        a,b,c = [schedule(g,n) for g in ('P1','P2','P3')]
        assert b == c[::-1] and len(b)==n and b[0]==0 and b[-1]==4
        for order in (a,b,c):
            torch.testing.assert_close(torch.stack([select(q,i) for i in order]).mean(0),q.mean(1))
    z = torch.randn(11,7,requires_grad=True)
    target = select(q,2)
    F.kl_div(z.log_softmax(-1),target,reduction='batchmean').backward()
    torch.testing.assert_close(z.grad,(z.softmax(-1)-target)/len(z))


def train(ds,group,seed):
    ie = ds=='iemocap'
    path = ROOT / (ds+'.pt')
    info = read(path.with_suffix('.json'))
    assert digest(path)==info['cache']
    folder = ROOT / f'{ds}_{group}_{seed}'
    folder.mkdir()
    os.chdir(folder)
    order = schedule(group,100 if ie else 50)
    steps = 4  # 120 IEMOCAP dialogues at batch size 32
    calls = 0
    def loss(z,q):
        nonlocal calls
        target = select(q,order[calls//steps])
        calls += 1
        return F.kl_div(z.log_softmax(-1),target,reduction='batchmean')

    if not ie:
        from experiments.o2_m3ed import run
        cfg=read(BASE/f'O2_M3ED_{ds.upper()}Peak_20261214/peak1.0_{seed}/config.json')
        raw=Path('/data2/yb/datasets/M3ED/official')
        assert digest(raw/cfg['pickle'])==cfg['sha256']
        data=run.load(raw,raw/cfg['pickle'])
        steps=(len(data['train'])+31)//32
        bank=torch.load(path,weights_only=True)
        assert list(bank)==list(data['train'])
        assert all(torch.equal(y,data['train'][k][-1]) for k,(_,y) in bank.items())
        targets={k:q.transpose(0,1) for k,(q,_) in bank.items()}
        write('baseline_config.json',cfg)
    write('job.json',dict(ds=ds,group=group,seed=seed,source=digest(Path(__file__)),target=info,
          order=order,steps=steps,torch=str(torch.__version__),cuda=torch.version.cuda,
          uuid=os.environ['CUDA_VISIBLE_DEVICES']))
    if ie:
        sys.path[:0]=[str(IE/'code'),str(IE)]
        import kd
        for name in ('base','code','source_commit.txt'):
            Path(name).symlink_to(IE/name)
        Path('iemocap.pt').symlink_to(path)
        write('iemocap.json',info)
        kd.ALPHA=1.
        def criterion(output,labels,auxiliary_weight,class_weights=None):
            assert class_weights is None
            mask,q=output['target']
            return {'loss':loss(output['logits'][mask],q)}
        kd.distill=criterion
        kd.run('train',ds,seed)
        kd.run('verify',ds,seed)
        best=read(Path(f'runs/iemocap_O2_seed{seed}/best_test_metrics.json'))
        result=dict(epoch=best['epoch'],peak=100*best['weighted_f1'])
    else:
        curve=[]
        def criterion(z,y,q,mask,weight):
            assert weight==1. and q.shape[0]==5
            return loss(z[mask],q.permute(1,2,0,3)[mask])
        def record(net,epoch):
            assert calls==steps*epoch
            val=run.score(net,data['test'],'cuda')['wf1']
            if not curve or val>max(curve):
                torch.save(net.state_dict(),'peak.pt')
            curve.append(val)
            write('curve.json',curve)
        run.mixed_kd=criterion
        net=run.fit(data,targets,seed,'cuda',cfg['epochs'],folder,lr=cfg['lr'],
                    dropout=cfg['dropout'],batch_size=cfg['batch_size'],epoch_hook=record)
        net.load_state_dict(torch.load('peak.pt',map_location='cuda',weights_only=True))
        assert run.score(net,data['test'],'cuda')['wf1']==max(curve)
        result=dict(epoch=curve.index(max(curve))+1,peak=max(curve),val_selected=read(Path('metrics.json'))['test']['wf1'])
    assert calls==len(order)*steps
    write('verified.json',result)
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='prepare':
        check()
        for ds in ('iemocap','f4','f1'):
            prepare(ds)
    else:
        ds,group,seed=sys.argv[1:]
        train(ds,group,int(seed))
