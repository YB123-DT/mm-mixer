import sys,json,torch,numpy as np
from pathlib import Path
from scipy.optimize import minimize,minimize_scalar
from scipy.special import softmax,rel_entr
root=Path.cwd()
parent=root.parent
ds=sys.argv[1]
names=['tav','tv','ta','av']
def read(p):return json.loads(p.read_text())
if ds=='meldB':
    src=np.load(root/'meldB.npz')
    y=src['y']
    assert len(y)==1109
    x=np.stack([src[k] for k in names],1)
elif ds=='f4':
    src=np.load(parent/'O2_ViewQuality_20261216/f4.npz')
    y=src['y']
    z=[torch.load(parent/f'O2_Evidence_1217/f4_dev_{j}.pt',map_location='cpu',weights_only=True) for j in range(3)]
    for v in z:np.testing.assert_array_equal(v['y'],y)
    p=torch.stack([v['z'].softmax(-1) for v in z]).numpy()
    np.testing.assert_allclose(p[2],src['tav'],atol=2e-6)
    x=np.stack([src[k] for k in names],1)
    x[:,0]=p.mean(0)
else:
    import os
    archive=parent/'O2_KDHigh_20261213'/ds
    sys.path[:0]=[str(archive/'code'),str(archive)]
    os.chdir(archive)
    import kd
    cfg=kd.setup(ds,42)
    folder=parent/'O2_LOMOBrier_20261216/iemocap_tav'
    keys=read(folder/'split.json')['calibration']
    data=kd.train.CSSDialogueDataset(cfg['training']['pickle'],ds,'train',dialogue_ids=keys)
    loader=list(kd.train.DataLoader(data,batch_size=32,collate_fn=kd.train.collate_dialogues))
    src=np.load(parent/'O2_CalPool_1217/iemocap.npz')
    y=src['y']
    assert data.dialogue_ids==keys
    np.testing.assert_array_equal(torch.cat([b['labels'][b['umask']] for b in loader]),y)
    probs=[]
    with torch.no_grad():
        for seed in (0,1,42):
            d=parent/f'O2_KDFold_20261214/4_{seed}'
            conf=read(d/'config.json')
            assert set(conf['train_ids'])==set(cfg['train_dialogue_ids'])-set(keys) and conf['pickle_hash']==cfg['pickle_sha256']
            net=kd.train.build_model(kd.train.MixerConfig(**cfg['model']))
            net.load_state_dict(torch.load(d/'final.pt',map_location='cpu',weights_only=True))
            net.eval()
            probs.append(torch.cat([net(b)['logits'][b['umask']].softmax(-1) for b in loader]))
    x=np.stack([src[k] for k in names],1)
    x[:,0]=torch.stack(probs).mean(0).numpy()
    os.chdir(root)
x=x.astype(float)
prior=np.array([.5,1/6,1/6,1/6])
def weights(a,l):
    u=a[np.arange(len(y)),:,y]
    r=minimize(lambda w:((1-u@w)**2).mean()+l*rel_entr(w,prior).sum(),prior,method='SLSQP',bounds=[(1e-9,1)]*4,constraints={'type':'eq','fun':lambda w:w.sum()-1},options={'ftol':1e-13})
    assert r.success
    return r.x.tolist()
t=[]
for a in x.transpose(1,0,2):
    z=np.log(a.clip(1e-12))
    r=minimize_scalar(lambda u:-np.log(softmax(z/u,axis=-1)[np.arange(len(y)),y].clip(1e-30)).mean(),bounds=(.1,20),method='bounded')
    assert r.success
    t.append(r.x)
one=x.copy()
one[:,0]=src['tav']
record=dict(views=names,n=len(y),temperature=t,prior=prior.tolist(),old=weights(one,0),unregularized=weights(x,0),reg=weights(x,.05),penalty=.05)
print(record)
Path(ds+'_reg.json').write_text(json.dumps(record,indent=2))
