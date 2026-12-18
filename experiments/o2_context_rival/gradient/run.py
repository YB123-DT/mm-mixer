import json,sys,os,torch,hashlib
from pathlib import Path
import torch.nn.functional as F
root=Path.cwd()
ds,mode,seed=sys.argv[1:]
seed=int(seed)
job=root/f'{ds}_{mode}_{seed}'
job.mkdir()
os.chdir(job)
stats=[]
def probe(z,y,q,loss):
    with torch.no_grad():
        p=z.softmax(-1)
        g=p-q
        h=p-F.one_hot(y,p.size(-1))
        dot=(g*h).sum(1)
        sq=h.square().sum(1)
        remove=(dot.clamp_max(0)/sq.clamp_min(1e-15))[:,None]*h
        rev=g.gather(1,y[:,None]).squeeze(1)>0
        conflict=dot<0
        good=q.argmax(1)==y
        both=good&(p.argmax(1)==y)
        stats.append(torch.stack([torch.ones_like(dot),rev,conflict,conflict&~rev,good,good&conflict,both,both&conflict,g.square().sum(1),remove.square().sum(1)],1).sum(0).cpu())
    if mode=='proj':
        term=(remove*z).sum()/len(y)
        loss=loss-(term-term.detach())
    if len(stats)==1:
        actual=torch.autograd.grad(loss,z,retain_graph=True)[0]*len(y)
        torch.testing.assert_close(actual,g-remove if mode=='proj' else g,atol=2e-6,rtol=1e-5)
    return loss
def flush():
    with open('trace.jsonl','a') as f:f.write(json.dumps(torch.stack(stats).sum(0).tolist())+'\n')
    stats.clear()
if ds!='f4':
    arc=root.parent/'O2_KDHigh_20261213'/ds
    sys.path[:0]=[str(arc/'code'),str(arc)]
    import kd
    kd.ALPHA=1.
    for name in ('base','code','source_commit.txt',ds+'.pt',ds+'.json'):
        Path(name).symlink_to(arc/'T1_A1'/name)
    def loss(out,labels,*args,**kw):
        mask,q=out['target']
        z=out['logits'][mask]
        return {'loss':probe(z,labels[mask],q,F.kl_div(z.log_softmax(-1),q,reduction='batchmean'))}
    evaluate=kd.train.evaluate
    def record(*args,**kw):
        if stats:flush()
        return evaluate(*args,**kw)
    kd.train.evaluate=record
    kd.distill=loss
    kd.run('train',ds,seed)
    kd.run('verify',ds,seed)
else:
    sys.path.insert(0,str(root.parent/'O2_KDViews_20261214'))
    from experiments.o2_m3ed import run as m
    arc=root.parent/'O2_M3ED_20261213/f4'
    cfg=json.loads((arc/'config.json').read_text())
    path=Path('/data2/yb/datasets/M3ED/official')/cfg['pickle']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['sha256']
    data=m.load(path.parent,path)
    teachers=[]
    for k in m.SEEDS:
        net=m.O2('m3ed')
        net.load_state_dict(torch.load(arc/f'ce_{k}/best.pt',map_location='cpu',weights_only=True))
        teachers.append(net.cuda().eval())
    target=m.cache(teachers,data['train'],'cuda:0')
    def loss(logits,y,qs,mask,weight):
        z=logits[mask]
        q=qs.mean(0)[mask]
        return probe(z,y[mask],q,F.kl_div(z.log_softmax(-1),q,reduction='batchmean'))
    m.mixed_kd=loss
    net=m.fit(data,target,seed,'cuda:0',50,job,epoch_hook=lambda *_:flush())
    net.load_state_dict(torch.load('best.pt',map_location='cpu',weights_only=True))
    assert abs(m.score(net,data['test'],'cuda:0')['wf1']-json.load(open('metrics.json'))['test']['wf1'])<1e-6
assert len(Path('trace.jsonl').read_text().splitlines())==(100 if ds=='iemocap' else 50)
Path('verified').touch()
