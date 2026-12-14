"""Train-only matched probability controls for teacher audio removal."""
import json
from pathlib import Path
import sys
import torch
from .attenuate import base, control, report
from .folds import build, cfg, ids, kd, seeds

groups=('massTA','massAV','temp','difficulty','earlyTV')


@torch.inference_mode()
def prepare():
    ref=torch.load('../O2_KDAttenuate_20261214/massTV.pt',weights_only=True)
    assert list(ref)==ids
    target,labels=zip(*ref.values())
    lengths=list(map(len,labels))
    target,y=torch.cat(target),torch.cat(labels)
    ind=torch.arange(len(y))
    assert target.shape==(5810,6)
    stats={}

    def save(name,q,**extra):
        assert torch.isfinite(q).all() and q.min()>=0
        torch.testing.assert_close(q.sum(1),torch.ones(len(y)))
        torch.save(dict(zip(ids,zip(q.split(lengths),labels))),name+'.pt')
        stats[name]=dict(true=q[ind,y].mean().item(),entropy=torch.special.entr(q).sum(1).mean().item(),
                         accuracy=(q.argmax(1)==y).float().mean().item(),**extra)
        print(name,stats[name],flush=True)

    for epoch in (100,20):
        old=torch.load(base/f'kd{epoch}.pt',weights_only=True)
        assert list(old)==ids and torch.equal(y,torch.cat([v[1] for v in old.values()]))
        p=torch.cat([v[0] for v in old.values()])
        if epoch==100:
            bank=torch.load(base/'logits100.pt',weights_only=True)
            z=torch.cat([bank[k][0] for k in ids],1).double()
            torch.testing.assert_close(z.softmax(-1).mean(0).float(),p)
            lo,hi=1.,100.
            for _ in range(40):
                t=(lo+hi)/2
                q=(z/t).softmax(-1).mean(0)
                if q[ind,y].mean()>target[ind,y].double().mean():
                    lo=t
                else:
                    hi=t
            assert abs(q[ind,y].mean()-target[ind,y].mean())<1e-6
            save('temp',q.float(),temperature=t)
            # Order utterances within class by CE on the full frozen ensemble.
            confidence=z.softmax(-1).mean(0)[ind,y]
            ranked=target.clone()
            for c in y.unique():
                ix=ind[y==c]
                ix=ix[confidence[ix].argsort(stable=True)]
                ranked[ix]=target[ix[target[ix,c].argsort(stable=True)]]
                assert torch.equal(ranked[ix,c],target[ix,c].sort().values)
            save('difficulty',control(p,ranked,y))
        nets=[]
        for s in seeds:
            net=build()
            path=base/f'teacher_{s}'/('final.pt' if epoch==100 else 'epoch20.pt')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            nets.append(net.eval())
        for name,m in ([('massTA','v'),('massAV','t')] if epoch==100 else [('earlyTV','a')]):
            values=[]
            order=[]
            for b in kd.loader(cfg,'train'):
                order.extend(b['dialogue_ids'])
                b[m].zero_()
                b.pop('physical_available',None)
                values.append(torch.stack([net(b)['logits'][b['umask'].bool()].softmax(-1)
                                           for net in nets]).mean(0))
            assert order==ids
            save(name,control(p,(p+torch.cat(values))/2,y))
    Path('targets.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        report(groups)
