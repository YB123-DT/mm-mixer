"""Remove J1 direct history edges during evaluation, using the same checkpoint."""
from run import *

torch.set_num_threads(3)
os.environ['JOINT']='J1'
for p in sorted(Path('runs').glob('*-J1/verify.json')):
    folder=p.parent
    if (folder/'intervention.json').exists():
        continue
    cfg=read(folder/'config.json')
    c=MixerConfig(**cfg['model'])
    data=CSSDialogueDataset(cfg['training']['pickle'],c.dataset,'test',dialogue_ids=cfg['test_dialogue_ids'])
    loader=DataLoader(data,batch_size=32,collate_fn=collate_dialogues)
    assert sha(folder/'best_test.pt')==read(p)['sha']
    model=build_model(c).eval()
    model.load_state_dict(torch.load(folder/'best_test.pt',map_location='cpu')['model'],strict=True)
    ref=read(folder/'best_test_predictions.json')
    stats={}
    for disable in ('none','first','second','both'):
        for index,block in enumerate(model.blocks):
            block.temporal.mode='J2' if disable in ('both',('first','second')[index]) else 'J1'
        res=evaluate(model,loader,torch.device('cpu'))
        assert res['labels']==ref['labels']
        if disable=='none':
            assert res['predictions']==ref['predictions']
        stats[disable]=dict(wf1=res['weighted_f1'],flips=sum(x!=y for x,y in zip(res['predictions'],ref['predictions'])))
    (folder/'intervention.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(folder,stats,flush=True)
