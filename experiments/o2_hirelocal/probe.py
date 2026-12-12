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
    model.load_state_dict(state,strict=True)
    data=CSSDialogueDataset(c['training']['pickle'],'iemocap','test',dialogue_ids=c['test_dialogue_ids'])
    loader=DataLoader(data,batch_size=32,collate_fn=collate_dialogues)
    ref=read(p/'best_test_predictions.json')
    orig=read(base/'runs'/key/'best_test_predictions.json')
    sub=['inner','outer'] if mode=='hire' else ['local_gate','history_gate']
    for act in ['on','all','layer1','layer2']+sub:
        for i,b in enumerate(model.blocks,1):
            b.modality.disable='all' if act==f'layer{i}' else act
        result=evaluate(model,loader,torch.device('cuda'))
        if act=='on':
            assert result==ref
        assert result['labels']==orig['labels']
        flips=lambda obj:sum(a!=b for a,b in zip(result['predictions'],obj['predictions']))
        w.writerow([mode,c['training']['seed'],act,result['weighted_f1']*100,(result['weighted_f1']-ref['weighted_f1'])*100,flips(ref),flips(orig)])
