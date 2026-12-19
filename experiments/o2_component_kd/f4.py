"""Use the archived M3ED runner and alter only the student's two blocks."""
import os,sys,json,hashlib,types
from pathlib import Path
import torch
from experiments.o2_m3ed import run as r
base=Path('../O2_M3ED_20261213/f4')
cfg=json.loads((base/'config.json').read_text())
dev='cuda:0'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
axis=sys.argv[1]
skip={'no_m':('.modality.',),'no_l':('.temporal.',),'no_d':('.ffn.','.norm.'),'fixed_gate':('.temporal.gate.',)}
def block(self,h,mask,speakers):
    if axis!='no_m':h=self.modality(h,mask)
    if axis!='no_l':h=self.temporal(h,mask,speakers)
    if axis!='no_d':h=h+self.ffn(self.norm(h))
    return h*mask[...,None]
def zero(self,x):return torch.zeros_like(x[...,:1])
original=r.O2
def student(dataset):
    net=original(dataset)
    for b in net.blocks:
        b.forward=types.MethodType(block,b)
        if axis=='fixed_gate':b.temporal.gate.forward=types.MethodType(zero,b.temporal.gate)
    return net
if axis=='prepare':
    path=Path('/data2/yb/datasets/M3ED/official')/cfg['pickle']
    assert sha(path)==cfg['sha256'] and cfg['torch']==torch.__version__
    data=r.load(path.parent,path)
    teachers=[]
    for seed in cfg['seeds']:
        net=original('m3ed').to(dev)
        folder=base/f'ce_{seed}'
        net.load_state_dict(torch.load(folder/'best.pt',map_location=dev,weights_only=True))
        assert r.score(net,data['test'],dev)['wf1']==json.loads((folder/'metrics.json').read_text())['test']['wf1']
        teachers.append(net.eval())
    q=r.cache(teachers,data['train'],dev)
    assert sum(v.shape[1] for v in q.values())==17427
    torch.save((data,q),'data.pt')
    keys,b=next(r.batches(data['train'],dev))
    t=torch.nn.utils.rnn.pad_sequence([q[k].transpose(0,1) for k in keys],batch_first=True).permute(2,0,1,3).to(dev)
    net=student('m3ed').to(dev).eval()
    net.load_state_dict(teachers[0].state_dict())
    assert torch.equal(net(b),teachers[0](b))
    for axis in skip:
        net=student('m3ed').to(dev)
        z=net(b)
        assert not z[~b['umask'].bool()].count_nonzero()
        r.pure_kd(z,t,b['umask']).backward()
        for name,p in net.named_parameters():
            off=name.startswith('blocks.') and any(part in name for part in skip[axis])
            if axis=='no_d':off=off and name.split('.')[2] in ('norm','ffn')
            assert (p.grad is None)==off,name
            if not off:assert torch.isfinite(p.grad).all()
        w=net.classifier.weight
        prev=w.detach().clone()
        torch.optim.AdamW(net.parameters()).step()
        assert not torch.equal(prev,w)
        print(axis,'verified',torch.cuda.max_memory_allocated())
else:
    assert axis in skip
    data,q=torch.load('data.pt',map_location='cpu',weights_only=False)
    r.O2=student
    for arg in sys.argv[2:]:
        seed=int(arg)
        folder=Path(f'{axis}_{seed}')
        folder.mkdir()
        (folder/'config.json').write_text(json.dumps(dict(cfg,axis=axis,seed=seed,gpu=os.environ['CUDA_VISIBLE_DEVICES'])))
        r.fit(data,q,seed,dev,50,folder)
        print('peak MiB',torch.cuda.max_memory_allocated()/2**20)
