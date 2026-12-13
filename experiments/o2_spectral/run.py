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
    seed,policy,lr,drop=tag.split('-')
    mode,md,epochs='baseline','1','100'
    key=f'Ses05-iemocap_O2_seed{seed}'
    os.environ['KD_MODE']=mode
    session,ref=key.split('-',1)
    assert mode in ('baseline','kd','early','decay','detach','available') and session=='Ses05'
    cfg=read(base/'runs'/(ref if int(seed) in (0,1,42) else 'iemocap_O2_seed0')/'config.json')
    cfg['training']['seed']=int(seed)
    args=argparse.Namespace(**cfg['training'])
    dest=Path('runs')/tag
    args.output=str(dest.resolve())
    assert args.selection=='test' and args.epochs==100 and args.causal
    args.test_ids=cfg["test_dialogue_ids"]
    args.train_ids=cfg["train_dialogue_ids"]
    assert len(args.test_ids)==31 and all(d.startswith(session) for d in args.test_ids)
    assert len(args.train_ids)==120 and all(not d.startswith(session) for d in args.train_ids)
    assert sha(Path(args.pickle))==cfg['pickle_sha256']
    args.epochs=int(epochs)
    args.lr=int(lr)/10000
    args.dropout=cfg['model']['dropout']=int(drop)/10
    args.modality_dropout=cfg['model']['modality_dropout']=int(md)/10
    assert args.seed==int(seed) and args.lr_scheduler=='cosine'
    c=MixerConfig(**cfg['model'])
    assert c.causal and c.block_order=='O2' and not args.class_weight
    args.policy=policy
    os.environ['POLICY']=policy
    run_training(args,c)
    ck=torch.load(dest/'best_test.pt',map_location='cpu')
    m=build_model(c).cuda().eval()
    m.load_state_dict(ck['model'],strict=True)
    data=CSSDialogueDataset(args.pickle,args.dataset,'test',dialogue_ids=args.test_ids)
    loader=DataLoader(data,batch_size=args.batch_size,collate_fn=collate_dialogues)
    res=evaluate(m,loader,torch.device('cuda'))
    assert res==read(dest/'best_test_predictions.json') and len(res['labels'])==1623
    audit=dict(mode=mode,gpu=os.environ['CUDA_VISIBLE_DEVICES'],reloaded=True,n=1623,sha=sha(dest/'best_test.pt'))
    (dest/'verify.json').write_text(json.dumps(audit,indent=2)+'\n')
