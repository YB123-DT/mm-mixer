"""Hold trained weights fixed and remove input conditioning or force every relation on."""
import os
import subprocess
import sys
import json
from pathlib import Path

import torch
from run import read, sha, MixerConfig, build_model, DataLoader, CSSDialogueDataset, collate_dialogues, evaluate
from dialogue_mixer.train import validate_biggpu_devices


def all_on(_, inputs, output):
    return inputs[1].unsqueeze(-1).expand_as(output).to(output.dtype)


def code_only(module, inputs):
    return torch.zeros_like(inputs[0]), inputs[1]


def diagnose(path):
    cfg=read(path/'config.json')
    mode=cfg['training']['filter_mode']
    os.environ['FILTER_MODE']=mode
    c=MixerConfig(**cfg['model'])
    model=build_model(c).eval().cuda()
    ck=path/'best_test.pt'
    assert sha(ck)==read(path/'verify.json')['checkpoint']
    model.load_state_dict(torch.load(ck,map_location='cpu')['model'],strict=True)
    test=CSSDialogueDataset(cfg['training']['pickle'],c.dataset,'test',dialogue_ids=cfg['test_dialogue_ids'])
    loader=DataLoader(test,batch_size=32,collate_fn=collate_dialogues)
    counts=[torch.zeros(3,8,dtype=torch.long,device='cuda') for _ in model.blocks]

    def hook(hist):
        def observe(module, inputs, output):
            code=(output.long()*output.new_tensor([1,2,4],dtype=torch.long)).sum(-1)
            hist.add_(torch.nn.functional.one_hot(code,8).sum((0,1)))
        return observe

    handles=[b.selector.register_forward_hook(hook(h)) for b,h in zip(model.blocks,counts)]
    ref=evaluate(model,loader,torch.device('cuda'))
    assert ref==read(path/'best_test_predictions.json')
    for h in handles:
        h.remove()
    result={'slot_hist':[h[:,1:].tolist() for h in counts]}
    if mode=='static':
        assert all(((h[:,1:]>0).sum(-1)==1).all() for h in counts)
    for name in ('code_only','all_on'):
        if name=='code_only':
            handles=[b.selector.register_forward_pre_hook(code_only) for b in model.blocks]
        else:
            handles=[b.selector.register_forward_hook(all_on) for b in model.blocks]
        alt=evaluate(model,loader,torch.device('cuda'))
        if name=='code_only' and mode=='static':
            assert alt==ref
        result[name]=dict(wf1=alt['weighted_f1'],flips=sum(p!=q for p,q in zip(ref['predictions'],alt['predictions'])))
        for h in handles:
            h.remove()
    print(path,ref['weighted_f1'],result['code_only'],result['all_on'],flush=True)
    (path/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    for run in sorted(Path('runs').glob('*-'+sys.argv[1]+'_O2_seed*')):
        diagnose(run)
