"""Control for class, full-model prediction and true-label probability bin."""
from groups import *
import numpy as np

def match(ds,seed):
    folder=base/f'runs/{ds}_O2_seed{seed}'
    c=read(folder/'config.json')
    net=build_model(MixerConfig(**c['model'])).cuda().eval()
    net.load_state_dict(torch.load(folder/'best_test.pt',map_location='cpu')['model'],strict=True)
    data=CSSDialogueDataset(c['training']['pickle'],ds,'train',dialogue_ids=c['train_dialogue_ids'])
    loader=DataLoader(data,batch_size=32,collate_fn=collate_dialogues)
    batches=[move_batch(b,'cuda') for b in loader]
    def logits(b,text=False):
        if text:
            b=dict(b,a=torch.zeros_like(b['a']),v=torch.zeros_like(b['v']))
        return net(b)['logits'][b['umask'].bool()]
    with torch.no_grad():
        z=torch.cat([logits(b) for b in batches])
        t=torch.cat([logits(b,True) for b in batches])
        y=torch.cat([b['labels'][b['umask'].bool()] for b in batches])
        pred=z.argmax(-1)
        g=2*(pred!=y).long()+(t.argmax(-1)!=y).long()
        p=z.softmax(-1).gather(1,y[:,None]).flatten()
        strata=(y*10+pred)*10+(p*10).long().clamp_max(9)
        masks=torch.stack([g==1,g==2,g==0,g==3]).float()
        original=masks.sum(1).tolist()
        assert original==list(np.array([b['n'] for b in read(Path(f'{ds}_{seed}.json'))['train']]).sum(0)[[1,2,0,3]])
        for idx in (0,1):
            counts=[torch.bincount(strata,weights=masks[j],minlength=1000) for j in (idx,idx+2)]
            # Keep all supported target rows, reweight control rows to match their counts.
            masks[idx]*=(counts[1][strata]>0)
            masks[idx+2]*=(counts[0]/counts[1].clamp_min(1))[strata]
            torch.testing.assert_close(torch.bincount(strata,weights=masks[idx],minlength=1000),
                                       torch.bincount(strata,weights=masks[idx+2],minlength=1000),atol=1e-3,rtol=1e-4)
    weights=[b.modality.value.weight for b in net.blocks]
    totals=[0,0]
    start=0
    for b in batches:
        u=logits(b)
        end=start+len(u)
        torch.testing.assert_close(z[start:end],u.detach())
        losses=masks[:,start:end]@F.cross_entropy(u,y[start:end],reduction='none')
        for j in range(4):
            grads=torch.autograd.grad(losses[j],weights,retain_graph=j!=3)
            for i,x in enumerate(grads):
                if isinstance(totals[i],int):
                    totals[i]=x.new_zeros((4,x.numel()),dtype=torch.double)
                totals[i][j]+=x.flatten()
        start=end
    result=dict(original=original,matched=masks.sum(1).tolist(),ess=(masks.sum(1).square()/masks.square().sum(1)).tolist())
    for i,tensor in enumerate(totals,1):
        u=F.normalize(tensor)
        result[str(i)]=(u@u.T).tolist()
    Path(f'control_{ds}_{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(ds,seed,original[:2],result['matched'][:2],result['ess'][2:],[(round(result[str(i)][0][1],3),round(result[str(i)][2][3],3)) for i in (1,2)],flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for ds in ('meld','iemocap'):
        for seed in (0,1,42):
            match(ds,seed)
