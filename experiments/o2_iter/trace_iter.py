"""Replay frozen models, no fitting or per-example selection."""
import os, json, statistics, time
from pathlib import Path
import torch
from sklearn.metrics import f1_score
from run import read,base,sha,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues,DataLoader
from dialogue_mixer.train import move_batch

torch.set_num_threads(1)
shared=base.parent/'MM_Mixer_O2Axes_20261212'
device='cuda'
def pct(x):
    return x.float().mean().item()*100

@torch.inference_mode()
def measure(mode,ds,seed,batches):
    key=f'{ds}_O2_seed{seed}'
    folder=base/'runs'/key if mode=='baseline' else shared/'runs'/('share-'+key) if mode=='s2' else Path('runs')/(mode+'-'+key)
    cfg=read(folder/'config.json')
    ck=folder/'best_test.pt'
    assert sha(ck)==(read(folder/'verification.json')['checkpoint_sha256'] if mode=='baseline' else read(folder/'verify.json')['checkpoint'])
    os.environ['AXIS_MODE']=mode
    model=build_model(MixerConfig(**cfg['model'])).cuda().eval()
    model.load_state_dict(torch.load(ck,map_location='cpu')['model'],strict=True)
    def forward():
        for batch in batches:
            model(batch)
        torch.cuda.synchronize()
    for _ in range(3):
        forward()
    times=[]
    for _ in range(15):
        t=time.perf_counter()
        forward()
        times.append(1000*(time.perf_counter()-t))
    steps=2 if mode=='baseline' else int(mode[1])
    if mode=='s2':
        model.blocks=torch.nn.ModuleList([model.blocks[0]]*4)
    states=[]
    handles=[b.register_forward_hook(lambda _,a,o:states.append(o[0])) for b in set(model.blocks)]
    chunks=[]
    for batch in batches:
        states.clear()
        valid=batch['umask'].bool()
        out=model(batch)
        h=torch.stack([x[valid].flatten(1) for x in states])
        z=model.classifier(h)
        torch.testing.assert_close(z[-1],out['logits'][valid],atol=2e-5,rtol=1e-4)
        chunks.append((h,z,batch['labels'][valid]))
    for hook in handles:
        hook.remove()
    h,z,y=[torch.cat(col,dim=axis) for col,axis in zip(zip(*chunks),(1,1,0))]
    pred=z.argmax(-1)
    ref=read(folder/'best_test_predictions.json')
    assert pred[steps-1].tolist()==ref['predictions'] and y.tolist()==ref['labels']
    correct=pred.eq(y)
    norm=h.norm(dim=-1)
    rows=[]
    for j in range(len(h)):
        row=dict(step=j+1,norm=norm[j].mean().item(),acc=pct(correct[j]),wf1=100*f1_score(y.cpu(),pred[j].cpu(),average='weighted'))
        if j:
            delta=(h[j]-h[j-1]).norm(dim=-1)
            row.update(change=delta.mean().item(),relative=pct(delta/norm[j-1].clamp_min(1e-8)),
                       flip=pct(pred[j]!=pred[j-1]),fixed=pct(correct[j]&~correct[j-1]),broken=pct(~correct[j]&correct[j-1]))
        rows.append(row)
    result=dict(mode=mode,ds=ds,seed=seed,n=len(y),steps=steps,ms=statistics.median(times),trajectory=rows)
    if len(h)==4:
        stable=(pred[0]==pred[1])&(pred[1]==pred[2])&(pred[2]==pred[3])
        first=correct[0]
        result.update(stable=pct(stable),late_win=pct(~first&correct[-1]),late_loss=pct(first&~correct[-1]),
                      never=pct(~correct.any(0)),always=pct(correct.all(0)))
        # Diagnostic only. Halting at utterance level retains full context computation.
        early=pred[0]==pred[1]
        choice=torch.where(early,pred[1],pred[3])
        result.update(exit2=pct(early),exit_wf1=100*f1_score(y.cpu(),choice.cpu(),average='weighted'))
    return result

if __name__=='__main__':
    import sys
    for ds in ['iemocap','meld']:
        cfg=read(base/f'runs/{ds}_O2_seed0/config.json')
        data=CSSDialogueDataset(cfg['training']['pickle'],ds,'test',dialogue_ids=cfg['test_dialogue_ids'])
        batches=[move_batch(b,device) for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
        for seed in [0,1,42]:
            for mode in sys.argv[1:]:
                result=measure(mode,ds,seed,batches)
                Path(f'trace/{mode}_{ds}_{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
                print(mode,ds,seed,round(result['ms'],2),flush=True)
