"""Path readout interventions and paired forward timing on a fixed padded test batch."""
import os
import sys
import json
import time
from statistics import median
from pathlib import Path
import subprocess
import torch
from run import (read,sha,MixerConfig,build_model,CSSDialogueDataset,
                 DataLoader,collate_dialogues,evaluate)
from dialogue_mixer.train import validate_biggpu_devices


@torch.no_grad()
def bench(model,raw):
    batch={k:raw[k].cuda() for k in ('t','a','v','qmask','umask','labels')}
    coeff=model.blocks[1].modality.path_coeff
    orig=coeff.clone()
    results={'on':[],'off':[]}
    for mode in ['on','off','off','on','on','off','off','on']:
        model.use_paths=mode=='on'
        coeff.copy_(orig)
        if not model.use_paths:
            coeff.zero_()
        for _ in range(4):
            model(batch)
        torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(20):
            model(batch)
        torch.cuda.synchronize()
        results[mode].append((time.perf_counter()-start)*50)
    model.use_paths=True
    coeff.copy_(orig)
    return dict(times_ms=results,ratio=median(results['on'])/median(results['off']),
                shape=list(batch['umask'].shape),valid=batch['umask'].sum().item())


@torch.no_grad()
def probe(path):
    audit=read(path/'verify.json')
    assert audit['checkpoint']==sha(path/'best_test.pt')
    cfg=read(path/'config.json')
    c=MixerConfig(**cfg['model'])
    m=build_model(c).cuda().eval()
    m.load_state_dict(torch.load(path/'best_test.pt',map_location='cpu')['model'],strict=True)
    test=CSSDialogueDataset(cfg['training']['pickle'], c.dataset,'test',dialogue_ids=cfg['test_dialogue_ids'])
    loader=DataLoader(test,batch_size=32,collate_fn=collate_dialogues)
    on=read(path/'best_test_predictions.json')
    assert evaluate(m,loader,torch.device('cuda'))==on
    coef=m.blocks[1].modality.path_coeff
    orig=coef.clone()
    result={}
    if cfg['training']['seed']==0:
        result['benchmark']=bench(m,next(iter(loader)))
    for mode in ['no_return','no_relay','tied_sources','off']:
        coef.copy_(orig)
        if mode=='off':
            m.use_paths=False
            coef.zero_()
        elif mode=='tied_sources':
            # Same mid and destination, average the two source coefficients.
            coef.copy_((orig+orig.flip((0,2)))/2)
        else:
            coef[:,:,int(mode=='no_relay')]=0
        alt=evaluate(m,loader,torch.device('cuda'))
        assert on['labels']==alt.pop('labels')
        paired=list(zip(on['labels'],on['predictions'],alt.pop('predictions')))
        alt.update(harmed=sum(a==b and a!=c for a,b,c in paired),
                   corrected=sum(a!=b and a==c for a,b,c in paired),
                   flips=sum(b!=c for _,b,c in paired))
        result[mode]=alt
    print(path,on['weighted_f1'],result['off']['weighted_f1'],flush=True)
    (path/'ablation.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    for p in sorted(Path('runs').glob(sys.argv[1]+'_O2_seed*')):
        probe(p)
