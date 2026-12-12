import os,csv,torch,sys
from pathlib import Path
from run import read,base,build_model,MixerConfig,CSSDialogueDataset,collate_dialogues,DataLoader,evaluate,sha
torch.set_num_threads(1)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['mode','seed','action','wf1','delta','flips','vs_o2'])
for p in sorted(Path('runs').iterdir()):
    mode,key=p.name.split('-',1)
    os.environ['AXIS_MODE']=mode
    c=read(p/'config.json')
    assert sha(p/'best_test.pt')==read(p/'verify.json')['checkpoint']
    model=build_model(MixerConfig(**c['model'])).cuda().eval()
    state=torch.load(p/'best_test.pt',map_location='cuda')['model']
    data=CSSDialogueDataset(c['training']['pickle'],'iemocap','test',dialogue_ids=c['test_dialogue_ids'])
    loader=DataLoader(data,batch_size=32,collate_fn=collate_dialogues)
    ref=read(p/'best_test_predictions.json')
    orig=read(base/'runs'/key/'best_test_predictions.json')
    for act in ['on','tie']+(['off','within_off','between_off'] if mode=='joint' else []):
        model.load_state_dict(state,strict=True)
        with torch.no_grad():
            for b in model.blocks:
                m=b.modality
                if act=='tie':
                    m.routes.copy_(m.routes.mean(0))
                if act.endswith('off'):
                    same=torch.eye(3,dtype=torch.bool,device='cuda').repeat_interleave(4,0).repeat_interleave(4,1)[~m.same_view]
                    if act=='off':
                        m.cross.zero_()
                    else:
                        m.cross[same if act=='within_off' else ~same]=0
        result=evaluate(model,loader,torch.device('cuda'))
        if act=='on':
            assert result==ref
        assert result['labels']==orig['labels']
        flips=lambda obj:sum(a!=b for a,b in zip(result['predictions'],obj['predictions']))
        w.writerow([mode,c['training']['seed'],act,result['weighted_f1']*100,(result['weighted_f1']-ref['weighted_f1'])*100,flips(ref),flips(orig)])
