"""Compare same-turn and history-only removal before each second-layer message."""
import os
import subprocess
import json
from itertools import permutations
from pathlib import Path
import torch
from sklearn.metrics import f1_score
from replay import (sha,base,MixerConfig,build_model,DataLoader,CSSDialogueDataset,
                    collate_dialogues,validate_biggpu_devices)


def read(p):
    return json.loads(p.read_text())


@torch.no_grad()
def probe(ds,seed,cache):
    root=base/'runs'/f'{ds}_O2_seed{seed}'
    cfg=read(root/'config.json')
    assert sha(root/'best_test.pt')==read(root/'verification.json')['checkpoint_sha256']
    for fn,digest in cfg['source_sha256'].items():
        assert sha(base/'code/dialogue_mixer'/fn)==digest
    key=(ds,tuple(cfg['test_dialogue_ids']),cfg['pickle_sha256'])
    if key not in cache:
        assert sha(cfg['training']['pickle'])==key[2]
        cache[key]=CSSDialogueDataset(cfg['training']['pickle'],ds,'test',dialogue_ids=list(key[1]))
    c=MixerConfig(**cfg['model'])
    assert c.block_order=='O2' and c.causal and c.layers==2 and c.modality_mixing_mode=='static'
    model=build_model(c).cuda().eval()
    model.load_state_dict(torch.load(root/'best_test.pt',map_location='cpu')['model'],strict=True)
    first,second=[b.modality for b in model.blocks]
    w=first.mixer.weight
    labels=[]
    preds={'ref':[]}
    captures=[]
    first_outputs=[]
    first.register_forward_hook(lambda _,args,y: first_outputs.append(y[0]))
    second.value.register_forward_hook(lambda _,args,y: captures.append(y))
    for raw in DataLoader(cache[key],batch_size=32,collate_fn=collate_dialogues):
        batch={k:raw[k].cuda() for k in ('t','a','v','qmask','umask','labels')}
        valid=batch['umask']
        labels.extend(batch['labels'][valid].tolist())
        captures.clear()
        first_outputs.clear()
        ref=model(batch)
        logits=ref['logits'][valid]
        preds['ref'].extend(logits.argmax(1).tolist())
        v=captures.pop()
        factual=first_outputs.pop()
        for src,mid in permutations(range(3),2):
            original=w[mid,src].clone()
            w[mid,src]=0
            model(batch)
            w[mid,src]=original
            alt=captures.pop()
            assert torch.equal(v[:,:,[src,3-src-mid]],alt[:,:,[src,3-src-mid]])
            removed=first_outputs.pop()
            first_outputs.clear()
            for regime in ('current','history'):
                counter=v.clone()
                base_h,other=(factual,removed) if regime=='current' else (removed,factual)
                # For each return position j, change just j or its strict past.
                # Future changes cannot affect j under the verified causal mask.
                def replace(_,args,res):
                    h=base_h.clone()
                    h[:,j]=other[:,j]
                    return h,res[1]
                handle=first.register_forward_hook(replace)
                for j in range(valid.size(1)):
                    model(batch)
                    counter[:,j]=captures.pop()[:,j]
                    first_outputs.clear()
                handle.remove()
                if regime=='history':
                    assert torch.equal(counter[:,0],v[:,0])
                else:
                    assert torch.equal(counter[:,0],alt[:,0])
                for dst in (src,3-src-mid):
                    def patch(_,args,res):
                        h,route=res
                        h=h.clone()
                        h[:,:,dst]+=route[:,:,dst,mid,None]*(counter[:,:,mid]-v[:,:,mid])
                        return h,route
                    handle=second.register_forward_hook(patch)
                    out=model(batch)
                    handle.remove()
                    first_outputs.clear()
                    assert torch.equal(captures.pop(),v) and torch.equal(out['routes'],ref['routes'])
                    assert torch.isfinite(out['logits']).all()
                    path=regime+'_'+''.join('TAV'[i] for i in (src,mid,dst))
                    preds.setdefault(path,[]).extend(out['logits'][valid].argmax(1).tolist())
        assert torch.equal(model(batch)['logits'][valid],logits)
    saved=read(root/'best_test_predictions.json')
    assert labels==saved['labels'] and preds['ref']==saved['predictions']
    result={}
    for path,p in preds.items():
        result[path]=dict(wf1=100*f1_score(labels,p,average='weighted'),
                          harmed=sum(y==a!=b for y,a,b in zip(labels,preds['ref'],p)),
                          fixed=sum(y==b!=a for y,a,b in zip(labels,preds['ref'],p)))
    print(ds,seed,result['ref']['wf1'],flush=True)
    return dict(ds=ds,seed=seed,checkpoint=sha(root/'best_test.pt'),data=key[2],config=sha(root/'config.json'),results=result)


if __name__=='__main__':
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    validate_biggpu_devices(gpu,subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    cache={}
    runs=[probe(ds,s,cache) for ds in ['iemocap','meld'] for s in [0,1,42]]
    Path('split_paths.json').write_text(json.dumps(dict(runs=runs,server='biggpu',gpu=gpu,
        torch=torch.__version__,script=sha(Path(__file__))),indent=1)+'\n')
