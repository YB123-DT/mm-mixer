"""Dialogue-wide deletion audit. Run beside measure.py and the replay archives."""
import csv
import numpy as np
from measure import DATA, SEEDS, scores


def expected(flags, labels):
    # Independent within-class utterance permutations for each teacher.
    # Inclusion-exclusion accounts for overlapping deletion successes.
    total = 0.
    for label in np.unique(labels):
        x = flags[labels == label]
        for bits in range(1, 8):
            cols = [j for j in range(3) if bits & (1 << j)]
            freq = x[:, :, cols].all(-1).mean(0)
            total += (-1)**(len(cols)+1) * len(x) * freq.prod()
    return total


def run(ds, split):
    archives = [np.load(f'{ds}_{seed}_{split}.npz') for seed in SEEDS]
    y = archives[0]['y']
    assert all(np.array_equal(a[k], archives[0][k]) for a in archives for k in ('y','lengths'))
    p = np.stack([a['p'] for a in archives], 1).astype(float)
    np.testing.assert_allclose(p.sum(-1), 1, atol=3e-7)
    p /= p.sum(-1, keepdims=True)
    prob = np.take_along_axis(p, y[:,None,None,None], -1)[...,0]
    gain = prob[:,:,1:] - prob[:,:,:1]
    js = scores(p)[0]
    pred = p.argmax(-1)
    wrong = (pred[:,:,0] != y[:,None]).all(1)
    same = (pred[:,:,0] == pred[:,:1,0]).all(1)
    top = np.eye(3, dtype=bool)[(js * gain.clip(min=0)).argmax(-1)]
    for group, mask in [('all', np.ones(len(y),bool)), ('wrong',wrong), ('same_wrong',wrong & same)]:
        for name, flag in [('positive', gain>0), ('gain05',gain>=.05),
                           ('gain10',gain>=.10), ('top_interference05',top & (gain>=.05)),
                           ('correct_after',pred[:,:,1:]==y[:,None,None])]:
            f = flag[mask]
            shared = f.all(1)
            count = shared.any(1).sum()
            null = expected(f,y[mask])
            assert 0 <= count <= len(f) and -1e-8 <= null <= len(f)+1e-8
            yield [ds,split,group,name,len(f),count,round(null,3),*shared.sum(0),
                   f.any(2).all(1).sum(),f.any((1,2)).sum()]


if __name__ == '__main__':
    with open('interference.csv','w') as out:
        w = csv.writer(out,lineterminator='\n')
        w.writerow('dataset split group event n common null_expected T A V each_any at_least_one'.split())
        for ds in DATA:
            for split in ('train','test'):
                w.writerows(run(ds,split))


def transfer(ds, split):
    files = [np.load(f'{ds}_{seed}_{split}.npz') for seed in SEEDS]
    y = files[0]['y']
    p = np.stack([a['p'] for a in files], 1).astype(float)
    p /= p.sum(-1, keepdims=True)
    prob = np.take_along_axis(p,y[:,None,None,None],-1)[...,0]
    gain = prob[:,:,1:] - prob[:,:,:1]
    js = scores(p)[0]
    right = p.argmax(-1)==y[:,None,None]
    for i,seed in enumerate(SEEDS):
        peers = [j for j in range(3) if j!=i]
        eligible = gain[:,i].max(1)>=.05
        for name,score in [('js',js),('gain',gain),('product',js*gain.clip(min=0))]:
            m = score[:,i].argmax(1)
            rows = np.arange(len(y))
            change = gain[rows,:,m][:,peers][eligible]
            before = right[:,peers,0][eligible]
            after = right[rows,:,m+1][:,peers][eligible]
            yield [ds,split,seed,name,len(change),(change>=.05).all(1).sum(),
                   (change<=-.05).all(1).sum(),(~before & after).sum(),(before & ~after).sum()]


if __name__ == '__main__':
    with open('transfer.csv','w') as out:
        w = csv.writer(out,lineterminator='\n')
        w.writerow('dataset split seed rule n both_gain05 both_loss05 fixed lost'.split())
        for ds in DATA:
            for split in ('train','test'):
                w.writerows(transfer(ds,split))
