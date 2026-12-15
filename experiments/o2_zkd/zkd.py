"""Paired Z0-Z3 ablation using the archived positive softmax caches."""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path.cwd()
BASE = ROOT.parent
IE = BASE/'O2_KDHigh_20261213/iemocap'
TV = BASE/'O2_ViewTransfer_20261215'
M3 = BASE/'O2_M3ED_F4Peak_20261214'


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data,indent=2))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(z):
    return (z-z.mean(-1,keepdim=True))/(z.std(-1,keepdim=True)+1e-7)


def target(p, group):
    assert p.shape[0]==3 and p.min()>0 and p.isfinite().all()
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]))
    return (norm(p.log()).softmax(-1) if group in ('Z1','Z3') else p).mean(0)


def loss(z,q,group):
    inp = norm(z) if group in ('Z2','Z3') else z
    return F.kl_div(inp.log_softmax(-1),q,reduction='batchmean')


def check():
    torch.manual_seed(42)
    x=torch.randn(3,8,7,dtype=torch.double)
    mask=torch.tensor([True]*6+[False]*2)
    for group in ('Z0','Z1','Z2','Z3'):
        z=torch.randn(8,7,dtype=torch.double,requires_grad=True)
        q=target(x.softmax(-1),group)
        expected=(norm(x) if group in ('Z1','Z3') else x).softmax(-1).mean(0)
        torch.testing.assert_close(q,expected)
        l=loss(z[mask],q[mask],group)
        s=norm(z) if group in ('Z2','Z3') else z
        ref=(expected*(expected.log()-s.log_softmax(-1)))[mask].sum(-1).mean()
        a,b=[torch.autograd.grad(v,z)[0] for v in (l,ref)]
        torch.testing.assert_close(a,b)
        assert a.isfinite().all() and not a[~mask].any() and a[mask].abs().sum()>0
    assert norm(torch.ones_like(x)).eq(0).all()


def prepare(ds):
    if ds=='iemocap':
        path=IE/'train_T3.pt'
        p,_,y=torch.load(path,map_location='cpu',weights_only=True)
        p=p.transpose(0,1)
        z0=IE/'T1_A1'
        meta=read(z0/'iemocap.json')
        assert digest(z0/'iemocap.pt')==meta['cache'] and meta['replay']==digest(path)
        cache=torch.load(z0/'iemocap.pt',map_location='cpu',weights_only=False)
        labels=[r[1] for r in cache.values()]
        assert torch.equal(torch.cat(labels),y)
        torch.testing.assert_close(p.mean(0),torch.cat([r[0] for r in cache.values()]))
        for s,h in meta['teachers'].items():
            assert h==digest(IE/f'base/iemocap_O2_seed{s}/best_test.pt')
    else:
        path=TV/'f4.pt'
        cache=torch.load(path,map_location='cpu',weights_only=True)
        p=torch.cat(list(cache.values()),1)
        meta=read(TV/'f4.json')['tav']
        for s,h in zip((0,1,42),meta['weights']):
            assert h==digest(BASE/f'O2_M3ED_20261213/f4/ce_{s}/best.pt')
        assert hashlib.sha256(p.numpy().tobytes()).hexdigest()==read(M3/'peak1.0_0/config.json')['target_sha256']
    for group in ('Z1','Z2','Z3'):
        q=target(p,group)
        if ds=='iemocap':
            data=dict(zip(cache,zip(q.split(list(map(len,labels))),labels)))
        else:
            data=dict(zip(cache,q.unsqueeze(0).split([v.shape[1] for v in cache.values()],1)))
        dest=ROOT/f'{ds}_{group}.pt'
        torch.save(data,dest)
        info=dict(cache=digest(dest),source=digest(path),teachers=meta,alpha=1.,temperature=1.,
                  teacher_std=group!='Z2',student_std=group!='Z1',
                  entropy=float(-(q*q.log()).sum(-1).mean()),n=len(q))
        write(dest.with_suffix('.json'),info)
        print(ds,group,len(q),info['entropy'])
    assert read(ROOT/f'{ds}_Z1.json')['entropy']==read(ROOT/f'{ds}_Z3.json')['entropy']


def train(ds,group,seed):
    folder=ROOT/f'{ds}_{group}_{seed}'
    path=ROOT/f'{ds}_{group}.pt'
    info=read(path.with_suffix('.json'))
    assert digest(path)==info['cache']
    folder.mkdir()
    os.chdir(folder)
    write('job.json',dict(ds=ds,group=group,seed=seed,source=digest(Path(__file__)),
                          target=info,torch=str(torch.__version__),cuda=torch.version.cuda,
                          uuid=os.environ['CUDA_VISIBLE_DEVICES']))
    if ds=='iemocap':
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
            return {'loss':loss(output['logits'][mask],q,group)}
        kd.distill=criterion
        kd.run('train',ds,seed)
        kd.run('verify',ds,seed)
        best=read(Path(f'runs/iemocap_O2_seed{seed}/best_test_metrics.json'))
        result=dict(epoch=best['epoch'],peak=100*best['weighted_f1'])
    else:
        from experiments.o2_m3ed import run
        cfg=read(M3/f'peak1.0_{seed}/config.json')
        raw=Path('/data2/yb/datasets/M3ED/official')
        assert digest(raw/cfg['pickle'])==cfg['sha256']
        data=run.load(raw,raw/cfg['pickle'])
        bank=torch.load(path,weights_only=True)
        assert list(bank)==list(data['train'])
        assert all(bank[k].shape==(1,len(row[-1]),7) for k,row in data['train'].items())
        write('baseline_config.json',cfg)
        curve=[]
        def criterion(z,y,q,mask,weight):
            assert weight==1. and q.shape[0]==1
            return loss(z[mask],q[0][mask],group)
        def record(net,epoch):
            val=run.score(net,data['test'],'cuda')['wf1']
            if not curve or val>max(curve):
                torch.save(net.state_dict(),'peak.pt')
            curve.append(val)
            write('curve.json',curve)
        run.mixed_kd=criterion
        net=run.fit(data,bank,seed,'cuda',cfg['epochs'],folder,lr=cfg['lr'],
                    dropout=cfg['dropout'],batch_size=cfg['batch_size'],epoch_hook=record)
        assert len(curve)==50
        net.load_state_dict(torch.load('peak.pt',map_location='cuda',weights_only=True))
        assert run.score(net,data['test'],'cuda')['wf1']==max(curve)
        result=dict(epoch=curve.index(max(curve))+1,peak=max(curve),val_selected=read(Path('metrics.json'))['test']['wf1'])
    write('verified.json',result)
    print(result)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='prepare':
        check()
        for ds in ('iemocap','f4'):
            prepare(ds)
    else:
        ds,group,seed=sys.argv[1:]
        assert ds in ('iemocap','f4') and group in ('Z1','Z2','Z3') and int(seed) in (0,1,42)
        train(ds,group,int(seed))
