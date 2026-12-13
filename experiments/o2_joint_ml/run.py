import argparse,json,os,sys,torch
from pathlib import Path
from prepare import base,sha
sys.path.insert(0,str(Path('code').resolve()))
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.train import run_training,evaluate,CSSDialogueDataset,DataLoader,collate_dialogues

def read(p):
    return json.loads(p.read_text())

if __name__=='__main__':
    tag=sys.argv[1]
    dataset,seed,mode=tag.split('-')
    cfg=read(base/'runs'/f'{dataset}_O2_seed{seed}'/'config.json')
    args=argparse.Namespace(**cfg['training'])
    dest=Path('runs')/tag
    args.output=str(dest.resolve())
    assert args.selection=='test' and args.causal and not args.class_weight
    assert sha(Path(args.pickle))==cfg['pickle_sha256']
    assert args.seed==int(seed) and args.lr_scheduler=='cosine'
    c=MixerConfig(**cfg['model'])
    assert c.causal and c.block_order=='O2'
    args.joint=mode
    os.environ['JOINT']=mode
    size={'iemocap':1623,'meld':2610}[dataset]
    run_training(args,c)
    ck=torch.load(dest/'best_test.pt',map_location='cpu')
    m=build_model(c).cuda().eval()
    m.load_state_dict(ck['model'],strict=True)
    data=CSSDialogueDataset(args.pickle,args.dataset,'test',dialogue_ids=cfg["test_dialogue_ids"])
    loader=DataLoader(data,batch_size=args.batch_size,collate_fn=collate_dialogues)
    res=evaluate(m,loader,torch.device('cuda'))
    assert res==read(dest/'best_test_predictions.json') and len(res['labels'])==size
    audit=dict(mode=mode,gpu=os.environ['CUDA_VISIBLE_DEVICES'],reloaded=True,n=size,sha=sha(dest/'best_test.pt'))
    (dest/'verify.json').write_text(json.dumps(audit,indent=2)+'\n')
