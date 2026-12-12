from run import *
from agreement import agreement,apply
import torch.nn.functional as F
torch.set_num_threads(1)
os.environ['AXIS_MODE']='baseline'
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
data=CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train',dialogue_ids=[i for i in cfg['train_dialogue_ids'] if not i.startswith('Ses04')])
b=collate_dialogues([data[i] for i in range(32)])
torch.manual_seed(0)
model=build_model(MixerConfig(**cfg['model']))
out=model(b)
params,g=agreement(model,b,out)
assert len(g)==3
valid=b['umask'].bool()
F.cross_entropy(out['logits'][valid],b['labels'][valid]).backward()
old={k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
counts=apply(params,g)
assert 0<sum(counts[1:])<12
for k,p in model.named_parameters():
    if k not in old: continue
    if k.endswith('modality.mixer.weight'):
        assert torch.equal(p.grad.diag(),old[k].diag())
    else:
        assert torch.equal(p.grad,old[k])
m=torch.nn.Parameter(torch.zeros(3,3))
a=torch.ones(3,3,3)
a[0,0,1]=-1
a[1,2,2]=-1
m.grad=a.sum(0)
apply([m],a.unsqueeze(1))
assert m.grad[0,1]==0 and m.grad[2,2]==1 and m.grad[1,0]==3
m.grad=a[:2].sum(0)
apply([m],a[:2].unsqueeze(1))
assert torch.equal(m.grad,a[:2].sum(0))
torch.optim.AdamW(model.parameters()).step()
assert all(p.isfinite().all() for p in params)
print(counts)
Path('checks.json').write_text(json.dumps({'agree':sum(p.numel() for p in model.parameters())})+'\n')
