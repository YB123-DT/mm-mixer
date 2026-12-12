"""Causal audio-slot baseline interventions on frozen validation folds."""
import os,sys,csv,torch
from pathlib import Path
root=Path('../MM_Mixer_O2General_20261212').resolve()
sys.path[:0]=[str(root/'code'),str(root)]
from run import read,sha,CSSDialogueDataset,DataLoader,collate_dialogues,MixerConfig,build_model
from dialogue_mixer.model import MODALITIES
from dialogue_mixer.train import move_batch
from sklearn.metrics import f1_score
torch.set_num_threads(1)
os.environ['AXIS_MODE']='baseline'
assert ''.join(MODALITIES).lower()=='tav'

def corrected(u,valid,q,mode):
    same=(q@q.transpose(1,2))>.5
    hist=torch.ones_like(same).tril(-1)&valid[:,None,:]
    own=hist&same
    active=valid&own.any(-1)
    group=own if mode.startswith('self') else hist
    if mode.startswith('recent'):
        # Same number of latest valid turns as the own-speaker condition.
        group=hist&(hist.flip(-1).long().cumsum(-1).flip(-1)<=own.sum(-1,keepdim=True))
    mean=(group.to(u.dtype)@u)/group.sum(-1,keepdim=True).clamp_min(1)
    delta=u-mean
    if mode.endswith('_norm'):
        delta=torch.nn.functional.normalize(delta,dim=-1)*u.norm(dim=-1,keepdim=True)
        active=active&(delta.norm(dim=-1)>1e-7)
    return torch.where(active[...,None],delta,u)

def check():
    u=torch.tensor([[[1.,2.],[5.,6.],[3.,4.],[3.,5.],[6.,6.]]])
    v=torch.tensor([[True,True,False,True,True]])
    q=torch.eye(2)[torch.tensor([[0,1,0,0,1]])]
    for m in ['self','dialogue','recent']:
        x=corrected(u,v,q,m)
        assert torch.equal(x[:,:3],u[:,:3])
        expected={'self':[2.,3.],'dialogue':[0.,1.],'recent':[-2.,-1.]}
        torch.testing.assert_close(x[0,3],torch.tensor(expected[m]))
        alt=u.clone()
        alt[:,4:]=999
        torch.testing.assert_close(corrected(alt,v,q,m)[:,:4],x[:,:4])
        torch.testing.assert_close(corrected(u,v,q,m+'_norm').norm(dim=-1),u.norm(dim=-1))
check()
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['fold','seed','layer','mode','speaker','n','wf1','delta','flips','fixed','broken'])
@torch.inference_mode()
def run(p):
    c=read(p/'config.json')
    fold=int(p.name.split('-')[1][-1])
    t=c['training']
    assert sha(p/'best_dev.pt')==read(p/'verify.json')['sha']
    assert sha(Path(t['pickle']))==c['pickle_sha256']
    assert all(k.startswith(f'Ses0{fold}') for k in c['dev_dialogue_ids']) and fold<=4
    model=build_model(MixerConfig(**c['model'])).cuda().eval()
    model.load_state_dict(torch.load(p/'best_dev.pt',map_location='cpu')['model'],strict=True)
    data=CSSDialogueDataset(t['pickle'],'iemocap','dev',dialogue_ids=c['dev_dialogue_ids'])
    batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
    y=torch.cat([b['labels'][b['umask']] for b in batches]).cpu().numpy()
    sp=torch.cat([b['qmask'][b['umask']].argmax(-1) for b in batches]).cpu().numpy()
    def hook(m,inputs,outputs):
        h,mask=inputs[:2]
        z,route=outputs
        u=m.value(m.norm(h)*mask.unsqueeze(-1))[:,:,1]
        new=corrected(u,mask[:,:,1],batch['qmask'].float(),mode)
        d=route[:,:,:,1,None]*(new-u).unsqueeze(-2)
        d[:,:,1]=0
        assert not d[~mask].any()
        return z+d,route
    def predict():
        nonlocal batch
        out=[]
        for batch in batches:
            out.append(model(batch)['logits'][batch['umask']].argmax(-1))
        return torch.cat(out).cpu().numpy()
    batch=None
    ref=read(p/'best_dev_predictions.json')
    on=predict()
    assert on.tolist()==ref['predictions'] and y.tolist()==ref['labels']
    for layer in ('1','2','both'):
        handles=[b.modality.register_forward_hook(hook) for i,b in enumerate(model.blocks,1) if layer in ('both',str(i))]
        for mode in ('self','dialogue','recent','self_norm','dialogue_norm','recent_norm'):
            off=predict()
            for speaker in ('all',0,1):
                idx=(sp>=0) if speaker=='all' else sp==speaker
                a,b,c=on[idx],off[idx],y[idx]
                score=lambda pred:100*f1_score(c,pred,average='weighted',zero_division=0)
                w.writerow([fold,t['seed'],layer,mode,speaker,len(c),score(b),score(b)-score(a),(a!=b).sum(),((a!=c)&(b==c)).sum(),((a==c)&(b!=c)).sum()])
        for handle in handles: handle.remove()
    assert (predict()==on).all()
    print(p.name,file=sys.stderr,flush=True)
for p in sorted((root/'runs').glob('baseline-Ses*')):
    run(p)
