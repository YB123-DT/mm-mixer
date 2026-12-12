"""Frozen interventions; no optimization or checkpoint selection."""
import json
import os
from pathlib import Path
import torch
from sklearn.metrics import f1_score
from run import read,sha,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues,DataLoader
from dialogue_mixer.train import move_batch

@torch.inference_mode()
def trace(folder,batches):
    cfg=read(folder/'config.json')
    audit=read(folder/'verify.json')
    os.environ['AXIS_MODE']=audit['mode']
    assert sha(folder/'best_test.pt')==audit['checkpoint']
    model=build_model(MixerConfig(**cfg['model'])).cuda().eval()
    state=torch.load(folder/'best_test.pt',map_location='cpu')['model']
    result={}
    for case in (['full','no_feedback','no_carry','neither'] if model.dual else ['full']):
        model.load_state_dict(state,strict=True)
        if case in ('no_feedback','neither'):
            model.feedback.weight.zero_()
        if case in ('no_carry','neither'):
            model.carry.weight.zero_()
        parts=[]
        for b in batches:
            v=b['umask'].bool()
            parts.append(torch.stack([z[v] for z in model(b)['answers']]))
        pred=torch.cat(parts,dim=1).argmax(-1).cpu()
        y=torch.cat([b['labels'][b['umask'].bool()] for b in batches]).cpu()
        if case=='full':
            ref=read(folder/'best_test_predictions.json')
            assert pred[-1].tolist()==ref['predictions'] and y.tolist()==ref['labels']
            full=pred[-1]
        ok=pred.eq(y)
        result[case]=dict(n=len(y),wf1=[100*f1_score(y,p,average='weighted') for p in pred],
                          fixes=int((~ok[0]&ok[-1]).sum()),breaks=int((ok[0]&~ok[-1]).sum()),
                          flips=int((full!=pred[-1]).sum()))
    return result

if __name__=='__main__':
    torch.set_num_threads(1)
    for ds in ('iemocap','meld'):
        cfg=read(Path(f'runs/R1-{ds}_O2_seed0/config.json'))
        assert sha(Path(cfg['training']['pickle']))==cfg['pickle_sha256']
        data=CSSDialogueDataset(cfg['training']['pickle'],ds,'test',dialogue_ids=cfg['test_dialogue_ids'])
        batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
        for mode in read(Path('plan.json')):
            for seed in (0,1,42):
                f=Path(f'runs/{mode}-{ds}_O2_seed{seed}')
                result=trace(f,batches)
                (f/'trace.json').write_text(json.dumps(result,indent=2)+'\n')
                print(f, result['full']['wf1'],flush=True)
