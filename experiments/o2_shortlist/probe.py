"""Run in a clean directory next to the immutable O2 snapshots."""
import os,sys,json,csv,torch
from pathlib import Path
mode=sys.argv[1]
source=Path.cwd().parent/('MM_Mixer_O2Axes_20261212' if mode=='joint' else 'MM_Mixer_O2Operators_20261212')
if mode=="k1":
    source=Path.cwd()
sys.path.insert(0,str(source))
os.chdir(source)
os.environ['AXIS_MODE']=mode
from run import base,read,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues,DataLoader,evaluate,sha
torch.set_num_threads(1)
device=torch.device('cuda')
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['mode','dataset','seed','action','wf1','delta','flips','fixed','broken','vs_o2_flips'])
for path in sorted(Path('runs').glob(mode+'-*')):
    cfg=read(path/'config.json')
    ds=cfg['model']['dataset']
    key=path.name.split('-',1)[1]
    assert sha(path/'best_test.pt')==read(path/'verify.json')['checkpoint']
    assert sha(Path(cfg['training']['pickle']))==cfg['pickle_sha256']
    net=build_model(MixerConfig(**cfg['model'])).to(device).eval()
    state=torch.load(path/'best_test.pt',map_location=device)['model']
    test=CSSDialogueDataset(cfg['training']['pickle'],ds,'test',dialogue_ids=cfg['test_dialogue_ids'])
    loader=DataLoader(test,batch_size=32,collate_fn=collate_dialogues)
    ref=read(path/'best_test_predictions.json')
    o2=read(base/'runs'/key/'best_test_predictions.json')
    assert ref['labels']==o2['labels']
    p=ref['predictions']
    for act in ['on','off','layer1_off','layer2_off']+(['intra_off','inter_off','shared_heads','diagonal_only'] if mode=='joint' else []):
        net.load_state_dict(state,strict=True)
        with torch.no_grad():
            for i,b in enumerate(net.blocks):
                if act=='on' or act==f'layer{2-i}_off':
                    continue
                if mode in ('kron','k1'):
                    if hasattr(b.modality,'up'):
                        b.modality.up.weight.zero_()
                else:
                    t=b.temporal.joint
                    eye=torch.eye(3,device=device)
                    if act=='shared_heads':
                        t.copy_(t.mean(1,keepdim=True).expand_as(t))
                    elif act=='diagonal_only':
                        t.mul_(eye)
                    elif act in ('intra_off','inter_off'):
                        t[int(act=='inter_off')].copy_(eye)
                    else:
                        t.copy_(eye)
        r=evaluate(net,loader,device)
        if act=='on':
            assert r==ref
        assert r['labels']==ref['labels']
        q=r['predictions']
        diff=lambda x,y:sum(a!=b for a,b in zip(x,y))
        fixed=sum(a!=c and b==c for a,b,c in zip(p,q,r['labels']))
        broken=sum(a==c and b!=c for a,b,c in zip(p,q,r['labels']))
        w.writerow([mode,ds,cfg['training']['seed'],act,r['weighted_f1']*100,(r['weighted_f1']-ref['weighted_f1'])*100,diff(p,q),fixed,broken,diff(p,o2['predictions'])])
