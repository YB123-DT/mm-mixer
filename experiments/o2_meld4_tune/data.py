"""Use only official train rows to build targets, with the train-only seed 42 teachers."""
import json
import sys
from pathlib import Path
import torch

root=Path(__file__).resolve().parent
old=root.parent/'O2_LOMOStudents_20261216'
src=root.parent/'O2_KDHigh_20261213/meld'
sys.path[:0]=[str(src/'code'),str(src),str(root.parent/'O2_ThreeViews_20261215')]
from three import mask_net
import kd
torch.set_num_threads(1)
read=kd.read
split=read(old/'meldB_tav/split.json')
train,dev=split['fit'],split['selection']
assert len(train)==1038 and len(dev)==114 and not set(train)&set(dev)
weights=read(old/'weights.json')['meldB']
tr=kd.train

def loader(cfg, ids):
    data=tr.CSSDialogueDataset(cfg['training']['pickle'],'meld','train',dialogue_ids=ids)
    return tr.DataLoader(data,batch_size=32,collate_fn=tr.collate_dialogues)

@torch.no_grad()
def prepare():
    hashes={}
    nets=[]
    for view in ('tav','tv','ta','av'):
        d=old/f'meldB_{view}'
        cfg=read(d/'fit/config.json')
        assert cfg['train_dialogue_ids']==train and cfg['test_dialogue_ids']==dev
        assert cfg['training']['seed']==42 and cfg['pickle_sha256']==split['feature_hash']
        path=d/'fit/best_test.pt'
        hashes[view]=kd.digest(path)
        assert hashes[view]==read(d/'verified.json')['checkpoint']
        net=kd.reload_model(cfg,path)
        if view!='tav':
            mask_net(net,view)
        nets.append(net)
    assert kd.digest(cfg['training']['pickle'])==split['feature_hash']
    bank={}
    for b in loader(cfg,train):
        mask=b['umask']
        logits=torch.stack([net(b)['logits'] for net in nets])
        assert torch.isfinite(logits).all()
        for j,k in enumerate(b['dialogue_ids']):
            bank[k]=(logits[:,j,mask[j]],b['labels'][j,mask[j]])
    assert list(bank)==train and sum(len(y) for _,y in bank.values())==9989
    torch.save(bank,'logits.pt')
    Path('teachers.json').write_text(json.dumps(dict(hashes=hashes,weights=weights,feature=split['feature_hash'],cache=kd.digest('logits.pt')),indent=2))
    print('verified',len(bank),weights,flush=True)

if __name__=='__main__':
    prepare()
