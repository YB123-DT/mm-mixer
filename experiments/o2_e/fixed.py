"""Fixed candidate training on IEMOCAP with the original O2 teacher bank."""
import json
from pathlib import Path
import sys

import torch
import kd


def prepare():
    src = Path('../../O2_KDHigh_20261213/iemocap/T1_A1')
    meta = kd.read(src/'iemocap.json')
    assert meta['cache'] == kd.digest(src/'iemocap.pt')
    for s in kd.SEEDS:
        assert meta['teachers'][str(s)] == kd.digest(f'base/iemocap_O2_seed{s}/best_test.pt')
    bank = torch.load(src/'iemocap.pt',map_location='cpu',weights_only=False)
    probs, labels = zip(*bank.values())
    p, y = torch.cat(probs), torch.cat(labels)
    k = {'E4':2,'E5':3}[mode]
    keep = torch.nn.functional.one_hot(y,6).bool()
    top = p.masked_fill(keep,-1).topk(k+1)
    assert (top.values[:,k-1] > top.values[:,k]).all()
    keep.scatter_(1,top.indices[:,:k],True)
    q = torch.where(keep,p,p.masked_fill(keep,0).sum(1,keepdim=True)/(5-k))
    assert torch.equal(q[keep],p[keep]) and q.min()>=0
    torch.testing.assert_close(q.sum(1),torch.ones(len(y)))
    if k == 2:
        old = torch.load('../../O2_E_20261214/iemocap/iemocap.bank',weights_only=False)
        torch.testing.assert_close(q,torch.cat([old[key][1][:,:,1] for key in bank]),rtol=0,atol=0)
    torch.save(dict(zip(bank,zip(q.split(list(map(len,labels))),labels))),'iemocap.pt')
    meta.update(method=mode,k=k,source_cache=meta['cache'],cache=kd.digest('iemocap.pt'))
    Path('iemocap.json').write_text(json.dumps(meta))
    kd.run('check',ds,seed)


if __name__ == '__main__':
    ds,mode,s,action=sys.argv[1:]
    seed=int(s)
    assert ds=='iemocap' and seed in kd.SEEDS and mode in ('E4','E5')
    torch.set_num_threads(1)
    kd.ALPHA=1.
    if action=='prepare':
        prepare()
    else:
        assert kd.read(Path('iemocap.json'))['method']==mode
        kd.run(action,ds,seed)
