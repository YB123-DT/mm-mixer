"""Use the same ridge diagnostic at the input and after each mixer operation."""
import json
import os
import subprocess
from pathlib import Path

import torch
from gradview import (read, base, sha, CSSDialogueDataset, DataLoader, collate_dialogues,
                      MixerConfig, build_model, validate_biggpu_devices)


@torch.no_grad()
def analyze(run, cache):
    ds=run['ds']
    path=base/'runs'/f"{ds}_O2_seed{run['seed']}"
    cfg=read(path/'config.json')
    assert sha(path/'best_test.pt')==run['model'] and sha(path/'config.json')==run['config']
    model=build_model(MixerConfig(**cfg['model'])).cuda().eval()
    model.load_state_dict(torch.load(path/'best_test.pt',map_location='cpu')['model'],strict=True)
    import copy
    trained=model.blocks[0].modality
    diagonal=copy.deepcopy(trained)
    diagonal.mixer.weight.copy_(torch.diag(diagonal.mixer.weight.diag()))
    torch.manual_seed(run['seed'])
    random_m=build_model(MixerConfig(**cfg['model'])).blocks[0].modality.eval().cuda()
    def scaled_copy(part):
        result=copy.deepcopy(random_m)
        setattr(result,part,copy.deepcopy(getattr(trained,part)))
        return result
    trained_value=scaled_copy('value')
    trained_route=scaled_copy('mixer')
    trained_route.norm.load_state_dict(trained.norm.state_dict())
    trained_value.norm.load_state_dict(trained.norm.state_dict())
    captures={}
    def hook(name):
        def record(_,args,z):
            captures[name]=z if torch.is_tensor(z) else z[0]
        return record
    model.blocks[0].register_forward_pre_hook(lambda _,args: captures.update(input=args[0]))
    for i,b in enumerate(model.blocks,1):
        for letter,part in [('M',b.modality),('L',b.temporal),('D',b)]:
            part.register_forward_hook(hook(letter+str(i)))
    sets=[]
    for split in ['train','test']:
        ids=cfg[split+'_dialogue_ids']
        k=(ds,split,tuple(ids),run['data'])
        if k not in cache:
            assert sha(cfg['training']['pickle'])==run['data']
            cache[k]=CSSDialogueDataset(cfg['training']['pickle'],ds,split,dialogue_ids=ids)
        chunks=[]
        for raw in DataLoader(cache[k],batch_size=32,collate_fn=collate_dialogues):
            batch={key:raw[key].cuda() for key in ('t','a','v','qmask','umask','labels')}
            out=model(batch)
            for name,m in [('diag',diagonal),('random',random_m),('trained_value',trained_value),('trained_route',trained_route)]:
                captures[name]=m(captures['input'],out['available'],None)[0]
            valid=batch['umask']
            assert torch.equal(captures['D2'],out['hidden'])
            chunks.append({key:z[valid] for key,z in dict(captures,avail=out['available']).items()})
        sets.append({key:torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]})
    results={}
    for stage in captures:
        results[stage]={}
        for i,label in enumerate('TAV'):
            peers=[j for j in range(3) if j!=i]
            def xy(values):
                h=values[stage].double()
                a=values['avail']
                design=torch.cat((h[:,peers].flatten(1),a[:,peers].double()),1)
                return design[a[:,i]],h[a[:,i],i]
            x,y=xy(sets[0])
            t,z=xy(sets[1])
            mu=x.mean(0)
            avg=y.mean(0)
            gram=(x-mu).T@(x-mu)
            coef=torch.linalg.solve(gram+0.01*gram.diag().mean()*torch.eye(len(gram),device=x.device,dtype=x.dtype),
                                    (x-mu).T@(y-avg))
            r2=1-((z-avg-(t-mu)@coef).square().sum()/(z-avg).square().sum()).item()
            if stage=='D2':
                assert abs(r2-run['views'][label]['r2'])<1e-6
            results[stage][label]=r2
    print(ds,run['seed'],results['input'],results['D2'],flush=True)
    return results


if __name__=='__main__':
    validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    cache={}
    rows=[dict(ds=r['ds'],seed=r['seed'],stages=analyze(r,cache)) for r in read(Path('gradview.json'))['runs']]
    Path('stages_view.json').write_text(json.dumps(rows,indent=1)+'\n')
