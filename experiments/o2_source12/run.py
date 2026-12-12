import argparse
import json
import os
from pathlib import Path
import sys

import torch
from prepare import base, sha

sys.path.insert(0, str(Path('code').resolve()))
from dialogue_mixer.model import MixerConfig, build_model
from dialogue_mixer.train import run_training, evaluate, CSSDialogueDataset, DataLoader, collate_dialogues


def read(p):
    return json.loads(p.read_text())


if __name__=='__main__':
    for key in sys.argv[1:]:
        old=base/'runs'/key.removeprefix('check_')
        cfg=read(old/'config.json')
        dest=Path('runs')/key
        args=argparse.Namespace(**cfg['training'])
        args.output=str(dest.resolve())
        assert sha(Path(args.pickle))==cfg['pickle_sha256']
        c=MixerConfig(**cfg['model'])
        assert c.causal and c.block_order=='O2' and c.static_groups==1 and not args.class_weight
        args.path_mode="source12_detached_delta"
        run_training(args,c)
        actual=read(dest/'config.json')
        assert actual['parameter_count']==cfg['parameter_count']+12
        for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
            assert cfg[k]==actual[k]
        saved=torch.load(dest/'best_test.pt',map_location='cpu')
        model=build_model(c).cuda().eval()
        model.load_state_dict(saved['model'],strict=True)
        test=CSSDialogueDataset(args.pickle,args.dataset,'test',dialogue_ids=cfg['test_dialogue_ids'])
        metrics=evaluate(model,DataLoader(test,batch_size=args.batch_size,collate_fn=collate_dialogues),torch.device('cuda'))
        assert metrics==read(dest/'best_test_predictions.json')
        coeff=model.blocks[1].modality.path_coeff.detach()
        assert torch.isfinite(coeff).all() and (coeff!=0).all()
        audit=dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,source=actual['source_commit'],
                   checkpoint=sha(dest/'best_test.pt'),weights=coeff.tolist(),reloaded=True,parameters=actual['parameter_count'])
        (dest/'verify.json').write_text(json.dumps(audit,indent=2)+'\n')
