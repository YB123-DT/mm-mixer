"""Replace selected layers with the original message function at evaluation."""
import os
import json
from pathlib import Path
import torch
from run import read, sha, MixerConfig, build_model, CSSDialogueDataset, DataLoader, collate_dialogues, evaluate

for folder in sorted(Path("runs").iterdir()):
    cfg=read(folder/'config.json')
    args=cfg['training']
    os.environ['AXIS_MODE']=args['axis_mode']
    net=build_model(MixerConfig(**cfg['model'])).cuda().eval()
    assert sha(folder/'best_test.pt')==read(folder/'verify.json')['checkpoint']
    net.load_state_dict(torch.load(folder/'best_test.pt',map_location='cpu')['model'],strict=True)
    data=CSSDialogueDataset(args['pickle'],'iemocap','test',dialogue_ids=cfg['test_dialogue_ids'])
    loader=DataLoader(data,batch_size=32,collate_fn=collate_dialogues)
    ref=read(folder/'best_test_predictions.json')
    result={}
    variants=[b.modality.variant for b in net.blocks]
    for replace in ('none','1','2','12'):
        for j,block in enumerate(net.blocks,1):
            block.modality.variant='baseline' if str(j) in replace else variants[j-1]
        metrics=evaluate(net,loader,torch.device('cuda'))
        if replace=='none':
            assert metrics==ref
        result[replace]=dict(wf1=metrics['weighted_f1']*100,flips=sum(a!=b for a,b in zip(metrics['predictions'],ref['predictions'])))
    (folder/'intervention.json').write_text(json.dumps(result,indent=2)+'\n')
    print(folder, result,flush=True)
