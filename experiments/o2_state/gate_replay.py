"""Replay W4 with equal weights and fixed training means by layer and modality."""
import json
import sys
from pathlib import Path

import torch

from axis_run import AxisModel, read, train, previous_indices


@torch.no_grad()
def run(ds, seed):
    key = f'{ds}_O2_seed{seed}'
    dest = Path('runs/W4')/key
    cfg = read(dest/'config.json')
    model = AxisModel(train.MixerConfig(**cfg['model']), 'W4').eval()
    saved = torch.load(dest/'best_test.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    axes = [b.temporal for b in model.blocks]
    result = {}
    for split in ('train','test'):
        data = train.CSSDialogueDataset(cfg['training']['pickle'],ds,split)
        assert data.dialogue_ids == cfg[split+'_dialogue_ids']
        loader = train.DataLoader(data,batch_size=32,shuffle=False,collate_fn=train.collate_dialogues)
        totals = torch.zeros(2,3,3,dtype=torch.float64)
        counts = torch.zeros_like(totals)
        predictions = {m:[] for m in ('full','equal','fixed')}
        for batch in loader:
            for axis in axes:
                axis.fixed_share = None
            out = model(batch)
            valid = batch['umask']
            mask = out['available'] & out['has_prior'].unsqueeze(-1)
            p = previous_indices(batch['qmask'],valid)
            y = batch['labels']
            shift = y != y.gather(1,p.clamp_min(0))
            for i,axis in enumerate(axes):
                for j,group in enumerate((mask,mask & shift[...,None],mask & ~shift[...,None])):
                    totals[i,j] += (axis.share*group).double().sum((0,1))
                    counts[i,j] += group.sum((0,1))
            if split=='test':
                predictions['full'].extend(out['logits'].argmax(-1)[valid].tolist())
                for mode in ('equal','fixed'):
                    for i,axis in enumerate(axes):
                        axis.fixed_share = torch.full_like(fixed[i],0.5) if mode=='equal' else fixed[i]
                    predictions[mode].extend(model(batch)['logits'].argmax(-1)[valid].tolist())
        assert (counts>0).all()
        if split=='train':
            fixed = (totals/counts)[:,0].float().reshape(2,1,1,3,1)
            result['fixed_share']=fixed.reshape(2,3).tolist()
        else:
            assert predictions['full']==read(dest/'audit.json')['full']
            result.update(predictions)
            result['state_share']=(totals/counts).tolist()
            result['counts']=counts.tolist()
    (dest/'gate.json').write_text(json.dumps(result))
    print(key,'verified',flush=True)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
