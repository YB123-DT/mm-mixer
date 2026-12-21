import sys,os,hashlib,json
from pathlib import Path
import numpy as np,torch
from sklearn.metrics import f1_score
base=Path('/data2/yb/multimodalERC')
out=Path.cwd()
ds,name=sys.argv[1:]
def enter(p):
 os.chdir(p);sys.path.insert(0,str(p))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
torch.set_grad_enabled(False)
torch.set_num_threads(1)
if ds=='f4':
 enter(base/'O2_M3ED_20261213')
 from experiments.o2_m3ed.stable import Native
 from experiments.o2_m3ed.run import load,batches
 root=Path('/data2/yb/datasets/M3ED/official')
 cfg=json.load(open(name+'_0/config.json'))
 data=load(root,root/cfg['feature'])['test']
 src=Path('native')/name
 assert sha(src/'model.py')==cfg['hashes']['model.py']
 model=Native(name,src)
 rows=list(batches(data,'cuda'))
else:
 if name=='cdcp':
  enter(Path('/data2/yb/paper/CDCP/runs/triples_20261216/seed0'))
  from model import CDCP
  from dataloader import IEMOCAPDataset
  dataset=IEMOCAPDataset(train=False)
  raw=[dataset[i] for i in range(len(dataset))]
 else:
  sys.path.insert(0,str(base/'MM_Mixer_Runtime_20261006/code'))
  from adapters import load
  model,raw,coll,meta,_=load(name,ds,'cuda')
  assert meta['weight_source']=='trained_checkpoint'
  dataset=coll.__self__
 rows=[]
 for key in raw:
  t,v,a,q,u,y,k=key
  rows.append(([k],{j:x.cuda()[None] for j,x in zip(['t','v','a','qmask','umask','y'],[t,v,a,q,u.bool(),y])}))
def forward(b):
 if ds=='f4':z=model(b)
 else:
  t,v,a,q=[b[k].transpose(0,1) for k in ('t','v','a','qmask')]
  u=b['umask'].float()
  if name=='dialoguernn':z=model(t,q,u,att2=True)[0].transpose(0,1)
  else:z=model(t,v,a,u,b['qmask'],u.sum(1).int().tolist())[3]
 assert z.shape[:2]==b['y'].shape
 return z[b['umask']].softmax(-1).cpu()
for seed in ([0,1,42] if ds=='f4' or name=='cdcp' else ['archive']):
 if ds=='f4':
  cp=Path(f'{name}_{seed}/best.pt')
  model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
 elif name=='cdcp':
  cp=Path(f'../seed{seed}/runs/causal/IEMOCAP/checkpoints/IEMOCAP/best_seed_{seed}.pt')
  ck=torch.load(cp,map_location='cpu',weights_only=False);a=ck['args']
  assert a.causal_context
  model=CDCP(a,a.Dataset,a.temp,1024,342,1582,a.n_head,n_classes=6,hidden_dim=a.hidden_dim,n_speakers=2,dropout=a.dropout)
  model.load_state_dict(ck['model_state_dict'])
 else:cp=Path(meta['checkpoint'])
 model.cuda().eval()
 P=[];S=[];Y=[];ids=[];lengths=[]
 for keys,b in rows:
  m=b['umask'];P.append(forward(b));Y.extend(b['y'][m].tolist());lengths.extend(m.sum(1).tolist());ids.extend(keys)
  for j in range(0,int(m.sum()),64):
   S.append(forward({k:x[m][j:j+64,None] for k,x in b.items()}))
 p,s=[torch.cat(x).numpy() for x in [P,S]]
 wf=f1_score(Y,p.argmax(1),average='weighted')*100
 idx=np.r_[0,np.cumsum(lengths)[:-1]]
 print(ds,name,seed,wf,np.abs(p[idx]-s[idx]).max(),ids[:1],cp.resolve(),sha(cp),flush=True)
 if ds=='f4':assert abs(wf-json.load(open(cp.parent/'metrics.json'))['test']['wf1'])<1e-5
 assert np.isfinite(p+s).all()
 np.savez(out/f'{ds}_{name}_{seed}.npz',p=p,s=s,y=Y,lengths=lengths,ids=ids)
