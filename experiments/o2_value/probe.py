"""Frozen diagnostics on train, plus a tied-Value intervention on test."""
import os,json,torch
from pathlib import Path
from run import read,base,build_model,MixerConfig,CSSDialogueDataset,DataLoader,collate_dialogues,evaluate
from dialogue_mixer.train import move_batch
from dialogue_mixer.surgery import split_grads,cosine

torch.set_num_threads(1)
device=torch.device('cuda')
graph=base.parent/'MM_Mixer_O2ResidualGraph_20261212'
for seed in [0,1,42]:
    key=f'iemocap_O2_seed{seed}'
    c=read(base/'runs'/key/'config.json')
    def loader(name):
        data=CSSDialogueDataset(c['training']['pickle'],'iemocap',name,dialogue_ids=c[name+'_dialogue_ids'])
        return DataLoader(data,batch_size=32,collate_fn=collate_dialogues)
    for mode in ['graph']+read(Path('plan.json')):
        folder={'O2':base/'runs'/key,'graph':graph/'runs'/('graph-'+key)}.get(mode,Path('runs')/(mode+'-'+key))
        if not (folder/'verify.json').exists() and mode not in ('O2','graph'):
            continue
        dest=Path('probe')/(mode+'-'+key+'.json')
        if dest.exists():
            continue
        os.environ['AXIS_MODE']='G1' if mode=='graph' else mode
        model=build_model(MixerConfig(**c['model'])).to(device).eval()
        state=torch.load(folder/'best_test.pt',map_location=device)['model']
        if mode in ('O2','graph'):
            for i,b in enumerate(model.blocks):
                prefix=f'blocks.{i}.modality.'
                state[prefix+'off']=b.modality.off
                state[prefix+'diff_value.weight']=state[prefix+'value.weight'].clone()
        model.load_state_dict(state,strict=True)
        test=loader('test')
        original=evaluate(model,test,device)
        old=read(folder/'best_test_predictions.json')
        flips=lambda out:sum(x!=y for x,y in zip(old['predictions'],out['predictions']))
        assert flips(original)==0 and old['labels']==original['labels']
        agg=torch.zeros(4,2,256,256,device=device)
        n=torch.zeros(4,device=device)
        for raw in loader('train'):
            batch=move_batch(raw,device)
            with torch.no_grad():
                text=model(dict(batch,a=torch.zeros_like(batch['a']),v=torch.zeros_like(batch['v'])))['logits'].argmax(-1)
            counts,parts=split_grads(model,batch,model(batch),text)
            agg+=torch.stack([torch.stack([r,h]) for _,r,h in parts])*counts[0]
            n+=counts
        assert n[0]==5810
        diag=[cosine(r,h).item() for r,h in agg]
        with torch.no_grad():
            distances=[]
            for b in model.blocks:
                m=b.modality
                w=m.value.weight
                distances.append((m.diff_value.weight-w).norm().item()/w.norm().item())
                m.diff_value.weight.copy_(w)
            tied=evaluate(model,test,device)
        rescued=sum(x!=z and y==z for x,y,z in zip(tied['predictions'],old['predictions'],old['labels']))
        harmed=sum(x==z and y!=z for x,y,z in zip(tied['predictions'],old['predictions'],old['labels']))
        between=[cosine(agg[i,k],agg[i+1,k]).item() for i in (0,2) for k in (0,1)]
        result=dict(between=between,rescued=rescued,harmed=harmed,mode=mode,seed=seed,counts=n.tolist(),cos=diag,relative_gap=distances,
                    reloaded_flips=flips(original),tied_flips=flips(tied),
                    tied_delta=100*(tied['weighted_f1']-original['weighted_f1']))
        dest.write_text(json.dumps(result,indent=2)+'\n')
        print(mode,seed,diag,flips(tied),flush=True)
