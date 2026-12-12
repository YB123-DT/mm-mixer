"""Measure same-input M update changes and link them to decisions."""
import os,json,torch
from pathlib import Path
from run import base, read, MixerConfig,build_model,CSSDialogueDataset,DataLoader,collate_dialogues
from dialogue_mixer.model import transport
from dialogue_mixer.train import move_batch

@torch.inference_mode()
def inspect(folder):
    cfg=read(folder/'config.json')
    args=cfg['training']
    mode=args['axis_mode']
    os.environ['AXIS_MODE']=mode
    net=build_model(MixerConfig(**cfg['model'])).cuda().eval()
    saved=torch.load(folder/'best_test.pt',map_location='cpu')
    net.load_state_dict(saved['model'],strict=True)
    original=base/'runs'/folder.name.split('-',1)[1]
    ref=read(original/'best_test_predictions.json')
    data=CSSDialogueDataset(args['pickle'],'iemocap','test',dialogue_ids=cfg['test_dialogue_ids'])
    batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
    sums=torch.zeros(2,2,device='cuda',dtype=torch.double)
    def measure(i):
        def hook(layer,inputs,outputs):
            h,mask=inputs[:2]
            x=layer.norm(h)*mask.unsqueeze(-1)
            w=outputs[1]
            raw=w@layer.value(x)
            changed=transport(layer,x,w,mask.unsqueeze(-1)&mask.unsqueeze(-2))
            sums[i,0]+=(changed-raw).double().square().sum()
            sums[i,1]+=raw.double().square().sum()
        return hook
    handles=[b.modality.register_forward_hook(measure(i)) for i,b in enumerate(net.blocks)]
    def forward():
        return torch.cat([net(b)['logits'][b['umask'].bool()] for b in batches])
    z=forward()
    for h in handles:
        h.remove()
    assert z.argmax(1).tolist()==read(folder/'best_test_predictions.json')['predictions']
    for b in net.blocks:
        b.modality.variant='baseline'
    raw=forward()
    pred=z.argmax(1)
    out=dict(ratio_pct=(100*(sums[:,0]/sums[:,1]).sqrt()).tolist(),
             mean_abs_logit_change=(z-raw).abs().mean().item(),
             flipped_off=int((pred!=raw.argmax(1)).sum()),
             flipped_vs_O2=int((pred.cpu()!=torch.tensor(ref['predictions'])).sum()),
             steps=sorted(set(int(x['step']) for x in saved['optimizer']['state'].values())),
             n=len(pred))
    if mode=='rotation':
        out['degrees']=[b.modality.angle.abs().mean().rad2deg().item() for b in net.blocks]
    print(folder.name,out)
    (folder/'impact.json').write_text(json.dumps(out,indent=2)+'\n')

for folder in sorted(Path('runs').iterdir()):
    inspect(folder)
