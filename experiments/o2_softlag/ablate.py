"""Compare the saved model with gains fixed to one, then all lag weights disabled at inference."""
import sys
from pathlib import Path
import torch
from run import read, sha, build_model, MixerConfig, CSSDialogueDataset, evaluate, DataLoader, collate_dialogues
from dialogue_mixer.train import validate_biggpu_devices
import os
import json
import subprocess

validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],subprocess.check_output(
    ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
torch.set_num_threads(1)
for path in sorted(Path('runs').glob(sys.argv[1]+'_O2_seed*')):
    audit = read(path/'verify.json')
    assert audit['checkpoint']==sha(path/'best_test.pt')
    cfg = read(path/'config.json')
    c = MixerConfig(**cfg['model'])
    m = build_model(c).cuda().eval()
    m.load_state_dict(torch.load(path/'best_test.pt', map_location='cpu')['model'], strict=True)
    test = CSSDialogueDataset(cfg['training']['pickle'], c.dataset,'test',dialogue_ids=cfg['test_dialogue_ids'])
    loader = DataLoader(test,batch_size=32,collate_fn=collate_dialogues)
    on = read(path/'best_test_predictions.json')
    assert evaluate(m,loader,torch.device('cuda'))==on
    results={}
    for name in ('lag_gate','lag'):
        with torch.no_grad():
            for block in m.blocks:
                getattr(block.modality,name).zero_()
        off=evaluate(m,loader,torch.device('cuda'))
        assert on['labels']==off.pop('labels')
        paired=list(zip(on['labels'],on['predictions'],off.pop('predictions')))
        off['harmed']=sum(a==b and a!=c for a,b,c in paired)
        off['corrected']=sum(a!=b and a==c for a,b,c in paired)
        off['flips']=sum(b!=c for _,b,c in paired)
        results[name]=off
    (path/'ablation.json').write_text(json.dumps(results,indent=2)+'\n')
    print(path,on['weighted_f1'],results['lag_gate']['weighted_f1'],results['lag']['weighted_f1'])
