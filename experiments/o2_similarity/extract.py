"""Replay one snapshot family per process to isolate model imports."""
import json, os, sys
from pathlib import Path
import torch

family=sys.argv[1]
root=Path('../MM_Mixer_O2'+family).resolve()
sys.path[:0]=[str(root/'code'),str(root)]
from run import read,sha,CSSDialogueDataset,DataLoader,collate_dialogues,MixerConfig,build_model
from dialogue_mixer.train import move_batch

@torch.inference_mode()
def extract():
    records=[]
    for p in sorted((root/'runs').glob('*-Ses0*')):
        mode,session,key=p.name.split('-')
        c=read(p/'config.json')
        t=c['training']
        assert session in ('Ses01','Ses02','Ses03','Ses04')
        ref=read(Path('../MM_Mixer_O2General_20261212/runs')/f'baseline-{session}-{key}'/'config.json')
        for k in ('model','train_dialogue_ids','dev_dialogue_ids','pickle_sha256'):
            assert c[k]==ref[k],k
        assert t['seed']==ref['training']['seed'] and t['selection']=='dev'
        assert sha(p/'best_dev.pt')==read(p/'verify.json')['sha']
        os.environ['AXIS_MODE']=mode if family.startswith('General') else 'baseline'
        os.environ['EDGE_POLICY']=mode
        model=build_model(MixerConfig(**c['model'])).cuda().eval()
        model.load_state_dict(torch.load(p/'best_dev.pt',map_location='cpu')['model'],strict=True)
        if session!=getattr(extract,'session',None):
            assert sha(Path(t['pickle']))==c['pickle_sha256']
            data=CSSDialogueDataset(t['pickle'],'iemocap','dev',dialogue_ids=c['dev_dialogue_ids'])
            batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
            assert sum([b['dialogue_ids'] for b in batches],[])==c['dev_dialogue_ids']
            extract.session=session
        y,h,z=[torch.cat(arr).cpu() for arr in zip(*[
            (b['labels'][b['umask']],o['fused'][b['umask']],o['logits'][b['umask']])
            for b in batches for o in [model(b)]])]
        saved=read(p/'best_dev_predictions.json')
        assert h.shape==(len(y),768) and y.tolist()==saved['labels']
        assert z.argmax(-1).tolist()==saved['predictions']
        torch.save((y,h,z),Path('cache')/p.name)
        records.append(dict(run=p.name,n=len(y),epoch=read(p/'best_dev_metrics.json')['epoch'],
                            checkpoint=sha(p/'best_dev.pt'),source=c['source_commit'],data=c['pickle_sha256']))
    Path(f'{family}.json').write_text(json.dumps(records,indent=2)+'\n')
    print(family,len(records))
extract()
