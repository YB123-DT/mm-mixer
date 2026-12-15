"""Compare training targets, never test targets, before and after Z-scoring."""
import csv
import torch
from zkd import IE, TV, ROOT, BASE, read, norm
from experiments.o2_m3ed import run


def measure(ds):
    if ds=='iemocap':
        p,_,y=torch.load(IE/'train_T3.pt',weights_only=True)
        p=p.transpose(0,1)
    else:
        cache=torch.load(TV/'f4.pt',weights_only=True)
        p=torch.cat(list(cache.values()),1)
        cfg=read(BASE/'O2_M3ED_20261213/f4/config.json')
        raw=BASE.parent/'datasets/M3ED/official'
        rows=run.load(raw,raw/cfg['pickle'])['train']
        assert list(cache)==list(rows)
        y=torch.cat([r[-1] for r in rows.values()])
    raw=p.mean(0)
    scaled=norm(p.log()).softmax(-1)
    assert torch.equal(p.argmax(-1),scaled.argmax(-1))
    q=scaled.mean(0)
    i=torch.arange(len(y))
    for group,a in [('Z0',raw),('Z1',q)]:
        row=torch.load(ROOT/f'{ds}_{"Z2" if group=="Z0" else "Z1"}.pt',weights_only=False)
        saved=torch.cat([v[0] for v in row.values()])
        torch.testing.assert_close(a,saved)
        yield [ds,group,len(y),float(a[i,y].mean()),float(-(a*a.log()).sum(-1).mean()),
               int((a.argmax(1)!=raw.argmax(1)).sum()),int((a.argmax(1)==y).sum())]


if __name__=='__main__':
    torch.set_num_threads(1)
    with open('targets.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('dataset teacher_group n mean_gold entropy_nats mean_argmax_changes mean_correct'.split())
        for ds in ('iemocap','f4'):
            w.writerows(measure(ds))
