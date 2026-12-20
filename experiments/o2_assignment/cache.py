from pathlib import Path
import torch, json, hashlib, sys
from dialogue_mixer import train as tr
torch.set_num_threads(1)
arm=sys.argv[1]
cfg=json.load(open('base.json'))
data=tr.CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train')
nets=[]
for s in [0,1,42]:
    d=Path(f'teacher_{arm}_{s}')
    assert (d/'verified').exists()
    net=tr.build_model(tr.MixerConfig(**cfg['model']))
    net.load_state_dict(torch.load(d/f'{s}_best.pt',map_location='cpu',weights_only=True))
    nets.append(net.eval())
cache={}
with torch.no_grad():
    for b in tr.DataLoader(data,batch_size=32,collate_fn=tr.collate_dialogues):
        q=torch.stack([m(b)['logits'].softmax(-1) for m in nets]).mean(0)
        for k,p,mask,y in zip(b['dialogue_ids'],q,b['umask'],b['labels']):
            cache[k]=(p[mask],y[mask])
assert list(cache)==cfg['train_dialogue_ids']
torch.save(cache,f'{arm}.pt')
Path(f'{arm}.sha256').write_text(hashlib.sha256(Path(f'{arm}.pt').read_bytes()).hexdigest())
