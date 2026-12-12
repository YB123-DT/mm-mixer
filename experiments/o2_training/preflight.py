from run import read,base,build_model,MixerConfig,CSSDialogueDataset,collate_dialogues
import os,torch,json
from pathlib import Path
torch.set_num_threads(1)
c=read(base/'runs/iemocap_O2_seed0/config.json')
ds=CSSDialogueDataset(c['training']['pickle'],'iemocap','train',dialogue_ids=c['train_dialogue_ids'])
b=collate_dialogues([ds[i] for i in range(8)])
assert len(ds)==120
b['v'][:,0]=0
counts={}
for mode in ['base32']+read(Path('plan.json')):
    torch.manual_seed(42)
    os.environ['AXIS_MODE']=mode
    m=build_model(MixerConfig(**c['model'])).eval()
    y=m(b)
    counts[mode+'_iemocap']=sum(p.numel() for p in m.parameters())
    if mode=='base32':
        ref=y['logits'].detach()
        state=m.state_dict()
        continue
    assert all(torch.equal(m.state_dict()[k],v) for k,v in state.items())
    assert y['hidden'][~y['available']].eq(0).all()
    assert torch.equal(ref,y['logits'])==(mode!='init32')
    if mode.startswith('base'):
        continue
    angles=[u.modality.angle for u in m.blocks]
    before=[a.detach().clone() for a in angles]
    y['logits'].square().mean().backward()
    torch.optim.AdamW(m.parameters(),lr=.0005).step()
    assert all(a.grad.isfinite().all() and not torch.equal(a,d) for a,d in zip(angles,before))
    with torch.no_grad():
        out=m(b)['logits']
        alt={k:v.clone() if torch.is_tensor(v) else v for k,v in b.items()}
        for k in 'tav':
            alt[k][:,2:]=0
        torch.testing.assert_close(out[:,:2],m(alt)['logits'][:,:2])
print(counts)
Path('checks.json').write_text(json.dumps(counts,indent=2)+'\n')
