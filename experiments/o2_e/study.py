"""O2 study. Launch from a dataset-specific job directory with archived code on PYTHONPATH."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


def solve(p, student, cap=2/3):
    """Project student onto the hull of three teachers with a capped simplex.
    For 2/3 the feasible weights form a hexagon. Check interior and six segments.
    """
    if cap == 1/3:
        return np.full(3, 1/3)
    assert cap == 2/3
    x = p.detach().cpu().double().numpy().reshape(-1, 3)
    y = student.detach().cpu().double().numpy().ravel()
    a = x[:, :2] - x[:, 2:]
    u = np.linalg.lstsq(a, y-x[:, 2], rcond=None)[0]
    w = np.r_[u, 1-u.sum()]
    if w.min() >= 0 and w.max() <= cap:
        return w
    v = np.array([[0,1,2],[0,2,1],[1,2,0],[2,1,0],[2,0,1],[1,0,2]])/3
    edges = np.roll(v, -1, axis=0)-v
    b = y[:, None]-x@v.T
    d = x@edges.T
    t = np.clip((b*d).sum(0)/np.maximum((d*d).sum(0), 1e-30), 0, 1)
    return (v + t[:, None]*edges)[((b-d*t)**2).sum(0).argmin()]


def stage(epoch, epochs, mode):
    step = epochs+1-epoch if mode == 'E3' else epoch
    return 0 if step*10 <= epochs*3 else 1 if step*10 <= epochs*7 else 2


@torch.no_grad()
def prepare(ds):
    cfg = kd.setup(ds, 0)
    src = Path('../../O2_KDHigh_20261213')/ds/'T1_A1'
    meta = kd.read(src/(ds+'.json'))
    assert meta['temperature'] == meta['alpha'] == 1
    assert kd.digest(src/(ds+'.pt')) == meta['cache']
    data = torch.load(src/(ds+'.pt'), map_location='cpu', weights_only=False)
    assert list(data) == cfg['train_dialogue_ids'] and not set(data).intersection(cfg['test_dialogue_ids'])
    models = []
    for seed in kd.SEEDS:
        ck = Path('base')/f'{ds}_O2_seed{seed}/best_test.pt'
        assert kd.digest(ck) == meta['teachers'][str(seed)]
        models.append(kd.reload_model(cfg, ck))
    bank = {}
    for batch in kd.loader(cfg,'train'):
        probs = torch.stack([m(batch)['logits'].softmax(-1) for m in models], -1)
        for i, key in enumerate(batch['dialogue_ids']):
            mask = batch['umask'][i]
            p = probs[i, mask]
            q, y = data[key]
            assert torch.equal(y, batch['labels'][i, mask])
            torch.testing.assert_close(p.mean(-1), q, atol=1e-6, rtol=0)
            top1, _ = construct(q,y,'K3',0)
            keep = torch.zeros_like(q,dtype=torch.bool).scatter_(1,y[:,None],True)
            ids = q.masked_fill(keep,-1).topk(2).indices
            keep.scatter_(1,ids,True)
            tail = q.masked_fill(keep,0).sum(1,keepdim=True)/(q.size(1)-3)
            top2 = torch.where(keep,q,tail)
            stages = torch.stack((top1,top2,q),-1)
            torch.testing.assert_close(stages.sum(1), torch.ones(len(y),3))
            assert torch.equal(stages[keep.new_zeros(q.shape).scatter_(1,y[:,None],True)],q.gather(1,y[:,None]).expand(-1,3))
            bank[key] = (p,stages)
    torch.save(bank,ds+'.bank')
    print(ds, len(bank), 'verified')


def run(ds, mode, seed, action):
    if action == 'verify':
        return kd.run(action,ds,seed)
    cfg = kd.setup(ds,seed)
    epochs = cfg['training']['epochs']
    steps = math.ceil(len(cfg['train_dialogue_ids'])/cfg['training']['batch_size'])
    meta = kd.read(Path(ds+'.json'))
    if action == 'check':
        meta.update(method=mode, cap=2/3 if mode=='E1' else None,
                    bank_sha256=kd.digest(ds+'.bank'), schedule=[stage(i,epochs,mode)
                    for i in range(1,epochs+1)] if mode!='E1' else None)
        Path(ds+'.json').write_text(json.dumps(meta, indent=2))
    assert meta['method'] == mode and kd.digest(ds+'.bank') == meta['bank_sha256']
    bank = torch.load(ds+'.bank',map_location='cpu',weights_only=False)
    assert list(bank) == cfg['train_dialogue_ids']
    calls = 0
    stats = []
    original = kd.train.build_model

    def attach(model, inputs, out):
        if model.training:
            out['ids'] = inputs[0]['dialogue_ids']

    def build(c):
        model = original(c)
        model.register_forward_hook(attach)
        return model

    vanilla = kd.distill

    def loss(out, labels, auxiliary_weight, class_weights=None):
        nonlocal calls
        mask, mean = out['target']
        epoch = calls//steps+1
        calls += 1
        assert epoch <= epochs
        table = torch.cat([bank[k][int(mode!='E1')] for k in out['ids']])
        if mode == 'E1':
            student = out['logits'][mask].detach().softmax(-1)
            w = solve(table,student)
            assert min(w)>=-1e-9 and max(w)<=2/3+1e-9 and abs(w.sum()-1)<1e-9
            target = table@table.new_tensor(w)
            stats.append([epoch,*w])
            if action == 'check':
                torch.testing.assert_close(table@table.new_tensor(solve(table,student,1/3)),mean.cpu())
                assert (target-student.cpu()).norm() <= (mean.cpu()-student.cpu()).norm()+1e-5
        else:
            j = meta['schedule'][epoch-1]
            target = table[:,:,j]
            stats.append([epoch,j])
        target = target.to(mean.device)
        if action == 'check':
            assert not target.requires_grad
            torch.testing.assert_close(target.sum(1),torch.ones(len(target)))
            # kd.run checks the gradient against its local reference to this tensor.
            mean.copy_(target)
        out['target'] = (mask,target)
        return vanilla(out,labels,auxiliary_weight,class_weights)

    kd.train.build_model = build
    kd.distill = loss
    kd.ALPHA = 1.
    kd.run(action,ds,seed)
    if action == 'train':
        assert calls == steps*epochs
        np.savetxt('steps.csv',stats,delimiter=',')


if __name__ == '__main__':
    import kd
    from candidate import construct
    torch.set_num_threads(1)
    dataset, method, s, task = sys.argv[1:]
    if task == 'prepare':
        prepare(dataset)
    else:
        assert method in ('E1','E2','E3') and task in ('train','check','verify')
        run(dataset,method,int(s),task)
