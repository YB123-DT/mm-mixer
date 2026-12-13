import argparse,json,os,sys,torch
from pathlib import Path
from prepare import base,sha
sys.path.insert(0,str(Path('code').resolve()))
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.train import run_training,evaluate,CSSDialogueDataset,DataLoader,collate_dialogues

def read(p):
    return json.loads(p.read_text())

if __name__=='__main__':
    mode,key=sys.argv[1:]
    assert mode in read(Path('plan.json'))
    os.environ['AXIS_MODE']='baseline'
    os.environ['DIRECTION']=mode
    session,ref=key.split('-',1)
    cfg=read(base/'runs'/ref/'config.json')
    args=argparse.Namespace(**cfg['training'])
    dest=Path('runs')/(mode+'-'+key)
    args.output=str(dest.resolve())
    args.axis_mode=mode
    args.selection='dev'
    del args.test_ids
    ids=cfg['train_dialogue_ids']
    args.train_ids=[x for x in ids if not x.startswith(session)]
    args.dev_ids=[x for x in ids if x.startswith(session)]
    assert args.dev_ids and len(ids)==120 and set(ids).isdisjoint(cfg['test_dialogue_ids'])
    assert sha(Path(args.pickle))==cfg['pickle_sha256']
    c=MixerConfig(**cfg['model'])
    assert c.causal and c.block_order=='O2' and not args.class_weight
    args.causal=False
    c=MixerConfig(**dict(cfg["model"],causal=False))
    run_training(args,c)
    actual=read(dest/'config.json')
    assert actual['parameter_count']==read(Path('checks.json'))[mode]
    assert actual['dev_dialogue_ids']==args.dev_ids and actual['train_dialogue_ids']==args.train_ids
    ck=torch.load(dest/'best_dev.pt',map_location='cpu')
    model=build_model(c).cuda().eval()
    model.load_state_dict(ck['model'],strict=True)
    dev=CSSDialogueDataset(args.pickle,args.dataset,'dev',dialogue_ids=args.dev_ids)
    loader=DataLoader(dev,batch_size=args.batch_size,collate_fn=collate_dialogues)
    ref=read(dest/'best_dev_predictions.json')
    results={}
    for act in ['on']:
        for block in model.blocks:
            block.modality.disable=act
        res=evaluate(model,loader,torch.device('cuda'))
        if act=='on':
            assert res==ref
        results[act]=[res['weighted_f1'],sum(x!=y for x,y in zip(ref['predictions'],res['predictions']))]
    audit=dict(mode=mode,gpu=os.environ['CUDA_VISIBLE_DEVICES'],reloaded=True,n=len(ref['labels']),
               sha=sha(dest/'best_dev.pt'),probe=results)
    (dest/'verify.json').write_text(json.dumps(audit,indent=2)+'\n')
