"""Training-only counts of alternatives marked with or without the primary class."""
from pathlib import Path
import csv
import json
import sys
from human import CODES, M3_LABELS, iem_train, m3_train


def together(labels, choices):
    # Return pair counts without storing rater IDs or individual ballots.
    return [[sum(a in row and b in row for row in choices) for b in labels] for a in labels]


def extract(root, path):
    original = iem_train(root)
    paired = iem_train(root, together)
    assert paired.keys() == original.keys()
    keep = {}
    for key, (code, *matrix) in paired.items():
        assert [matrix[i][i] for i in range(len(matrix))] == original[key][2:]
        if code in CODES:
            i = CODES.index(code)
            row = matrix[i]
            row[i] = 0
            keep[key] = row
    path.write_text(json.dumps(keep, sort_keys=True))
    print('IEMOCAP pair counts for training only', len(keep))


def audit(ds):
    import torch
    import pickle
    from torch.nn.functional import one_hot
    from audit import BASE, read, M3, sha256
    b = torch.load(ds+'.bundle', weights_only=False)
    keys, y, valid = b['keys'], b['y'], b['valid']
    c = b['p'].size(2)
    if ds == 'iemocap':
        cfg = read(BASE/'base/iemocap_O2_seed0/config.json')
        raw = Path(cfg['training']['pickle']).read_bytes()
        assert sha256(raw).hexdigest() == cfg['pickle_sha256']
        data = pickle.loads(raw, encoding='latin1')
        assert set(keys) == set(data[10]) and not set(keys).intersection(data[11])
        ids = [k for d in keys for k in data[0][d]]
        table = read('iem_pairs.json')
        assert set(table) == {uid for uid, keep in zip(ids, valid.tolist()) if keep}
        co = torch.tensor([table.get(uid, [0]*c) for uid in ids])
        records = read('iem_train.json')
        counts = torch.tensor([records[uid][1:] for uid in ids])
    else:
        ballots = m3_train(M3, together)
        assert set(keys) == set(ballots)
        rows = [row for k in keys for row in ballots[k]]
        assert [r[0] for r in rows] == y.tolist() and c == len(M3_LABELS)
        matrix = torch.tensor([r[1:] for r in rows])
        co = matrix[torch.arange(len(y)),y]
        diag = matrix.diagonal(dim1=1, dim2=2)
        counts = torch.cat((torch.full((len(y),1),3), diag), dim=1)
    assert torch.equal(counts[:,1:]/counts[:,:1], b['h'])
    gt = one_hot(y, c).bool()
    rivals = counts[:,1:].masked_fill(gt,0) * valid[:,None]
    co = co.masked_fill(gt,0)
    exclusive = rivals-co
    assert (exclusive>=0).all() and (co>=0).all()
    assert (co <= counts[:,1:][gt][:,None]).all()
    assert (exclusive<=counts[:,:1]-counts[:,1:][gt][:,None]).all()
    dest = ds+'.pairs'
    torch.save(dict(co=co, exclusive=exclusive, keys=keys, y=y, counts=counts),dest)
    print(ds,sha256(Path(dest).read_bytes()).hexdigest())
    q = b['p'].mean(1)
    rival = q.masked_fill(gt,-1).argmax(1)
    index = torch.arange(len(y))
    a = (co.sum(1)>0)
    u = (exclusive.sum(1)>0)
    masks = dict(none=~(a|u),exclusive=u&~a,co=a&~u,both=u&a)
    for name, m in masks.items():
        mask = m & valid
        if not mask.any():
            continue
        rate = lambda v: round(100*float(v[mask].double().mean()),4)
        yield [ds,name,int(mask.sum()),round(100*float(mask.sum()/valid.sum()),4),
               int(co[mask].sum()),int(exclusive[mask].sum()),
               rate(q.argmax(1)==y),rate(q[gt]),rate((co[index,rival]>0)),
               rate(exclusive[index,rival]>0)]


if __name__=='__main__':
    if len(sys.argv) == 3:
        extract(Path(sys.argv[1]),Path(sys.argv[2]))
    else:
        with open('coannotation.csv','w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(('dataset split n fraction co_votes exclusive_votes '
                          'ce_train_acc ce_true_prob co_matches_rival exclusive_matches_rival').split())
            for dataset in ('iemocap','f4'):
                out.writerows(audit(dataset))
