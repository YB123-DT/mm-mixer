"""On biggpu, run beside a symlink to the frozen filter archive's code."""
import json
import os
import subprocess
from pathlib import Path

import torch
from diagnose import (read, sha, MixerConfig, build_model, CSSDialogueDataset,
                      DataLoader, collate_dialogues, evaluate, validate_biggpu_devices, all_on)
from prepare import lag

root = lag.parent/'MM_Mixer_O2Filter_20261212'


@torch.no_grad()
def audit(path):
    cfg = read(path/'config.json')
    os.environ['FILTER_MODE'] = cfg['training']['filter_mode']
    c = MixerConfig(**cfg['model'])
    check = read(path/'verify.json')
    assert sha(path/'best_test.pt') == check['checkpoint']
    assert sha(Path('code/dialogue_mixer/model.py')) == check['source'].split('+filter-')[1]
    model = build_model(c).cuda().eval()
    model.load_state_dict(torch.load(path/'best_test.pt', map_location='cpu')['model'], strict=True)
    data = cfg['training']['pickle']
    assert sha(Path(data)) == cfg['pickle_sha256']
    test = CSSDialogueDataset(data,c.dataset,'test',dialogue_ids=cfg['test_dialogue_ids'])
    loader = DataLoader(test,batch_size=32,collate_fn=collate_dialogues)
    for b in model.blocks:
        b.selector.register_forward_hook(all_on)
    prior = evaluate(model,loader,torch.device('cuda'))
    assert prior['weighted_f1'] == read(path/'diagnosis.json')['all_on']['wf1']
    for b in model.blocks:
        b.modality.lag.zero_()
    bare = evaluate(model,loader,torch.device('cuda'))
    assert bare['labels']==prior['labels']
    return dict(checkpoint=check['checkpoint'],all_on=prior['weighted_f1'],bare=bare['weighted_f1'])


if __name__=='__main__':
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    validate_biggpu_devices(gpu,subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    out=dict(server='biggpu',gpu=gpu,torch=torch.__version__,script=sha(Path(__file__)),runs={})
    for path in sorted((root/'runs').glob('*_O2_seed*')):
        out['runs'][path.name]=audit(path)
        print(path.name,out['runs'][path.name]['bare'],flush=True)
        Path('bare.json').write_text(json.dumps(out,indent=2)+'\n')
