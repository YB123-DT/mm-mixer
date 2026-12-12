"""Paired M-edge intervention by session and by speaker, never reading Ses05 outcomes."""
import os,sys,csv,torch,itertools
from pathlib import Path
from run import read,sha,CSSDialogueDataset,DataLoader,collate_dialogues,MixerConfig,build_model
from dialogue_mixer.model import MODALITIES
from dialogue_mixer.train import move_batch
from sklearn.metrics import f1_score

torch.set_num_threads(1)
assert ''.join(MODALITIES).lower()=='tav'
mode=sys.argv[1]
paired=len(sys.argv)>2
root=Path('../MM_Mixer_O2General_20261212') if mode=='baseline' else Path('.')
os.environ['AXIS_MODE']='baseline'
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['mode','fold','seed','epoch','split','session','speaker','layer','edge','n','on','off','gain','helped','hurt','flips'])
@torch.inference_mode()
def probe(p):
    c=read(p/'config.json')
    fold=int(p.name.split('-')[1][-1])
    t=c['training']
    assert sha(p/'best_dev.pt')==read(p/'verify.json')['sha']
    assert sha(Path(t['pickle']))==c['pickle_sha256']
    model=build_model(MixerConfig(**c['model'])).cuda().eval()
    ck=torch.load(p/'best_dev.pt',map_location='cpu')
    model.load_state_dict(ck['model'],strict=True)
    params=[b.modality.mixer.weight for b in model.blocks]
    orig=[x.clone() for x in params]
    for split in ('dev','train'):
        ids=c[split+'_dialogue_ids']
        data=CSSDialogueDataset(t['pickle'],'iemocap',split,dialogue_ids=ids)
        batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
        def predict():
            return torch.cat([model(b)['logits'][b['umask']].argmax(-1) for b in batches]).cpu().numpy()
        y=torch.cat([b['labels'][b['umask']] for b in batches]).cpu().numpy()
        speaker=torch.cat([b['qmask'][b['umask']].argmax(-1) for b in batches]).cpu().numpy()
        session=torch.cat([torch.tensor([int(x[4]) for x in b['dialogue_ids']])[:,None].expand_as(b['umask'].cpu())[b['umask'].cpu()] for b in batches]).numpy()
        assert set(session)==({fold} if split=='dev' else set(range(1,5))-{fold})
        on=predict()
        if split=='dev':
            ref=read(p/'best_dev_predictions.json')
            assert ref['predictions']==on.tolist() and ref['labels']==y.tolist()
        for i,j in ([(0,1)] if paired else itertools.permutations(range(3),2)):
            for layer in ('both',1,2):
                for k,weight in enumerate(params,1):
                    if layer in ('both',k):
                        weight[i,j]=0
                        if paired: weight[2,1]=0
                off=predict()
                for weight,a in zip(params,orig):
                    weight.copy_(a)
                for ses in sorted(set(session)):
                    for sp in ('all',0,1):
                        mask=session==ses
                        if sp!='all':
                            mask &= speaker==sp
                        labels=y[mask]
                        a,b=on[mask],off[mask]
                        score=lambda z:100*f1_score(labels,z,average='weighted',zero_division=0)
                        x,z=score(a),score(b)
                        w.writerow([mode,fold,t['seed'],ck['epoch'],split,ses,sp,layer,'A->TV' if paired else 'TAV'[j]+'->'+'TAV'[i],len(a),x,z,x-z,((a==labels)&(b!=labels)).sum(),((a!=labels)&(b==labels)).sum(),(a!=b).sum()])
        assert (predict()==on).all()
for p in sorted((root/'runs').glob(mode+'-Ses*')):
    probe(p)
    sys.stdout.flush()
    print(p,file=sys.stderr,flush=True)
