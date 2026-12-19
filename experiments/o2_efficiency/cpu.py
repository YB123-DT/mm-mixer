import ast
import sys,os,time,json,statistics,hashlib,random,subprocess
from pathlib import Path
import torch,numpy as np
from types import SimpleNamespace
base=Path('/data2/yb/multimodalERC')
dest=Path.cwd()
name,mode=sys.argv[1:]
dev='cpu'
assert mode in ('cpu','count')
sys.path.insert(0,str(base/'MM_Mixer_Runtime_20261006/code'))
from measure import select,Batch,move,load,verify_output,gpu_processes
mag=base/'MM_Mixer_MAGTKD_20261007'
src=(mag/'measure_costs.py').read_text()
exec(src[src.index('from collections'):src.index('def main():')])
torch.set_num_threads(1)
seed()
if dev=='cpu':
 torch.backends.mkldnn.enabled=False
 torch.Tensor.cuda=lambda self,*args,**kw:self.cpu()
 torch.nn.Module.cuda=lambda self,*args,**kw:self.cpu()
bs=16
batches=[]
source='checkpoint'
def enter(p):
 os.chdir(p);sys.path.insert(0,str(p))
if name=='mixer':
 enter(base/'O2_KDHigh_20261213/iemocap')
 sys.path.insert(0,str(Path.cwd()/'code'))
 import kd
 cfg=kd.setup('iemocap',0)
 cp=Path('T1_A1/runs/iemocap_O2_seed0/best_test.pt')
 model=kd.reload_model(cfg,cp)
 dl=kd.loader(cfg,'test')
 batches=[move(b,dev) for b in torch.utils.data.DataLoader(dl.dataset,batch_size=bs,collate_fn=dl.collate_fn)]
 def forward(b):return model(b)['logits']
elif name=='cdcp':
 enter(Path('/data2/yb/paper/CDCP/runs/triples_20261216/seed0'))
 from model import CDCP
 from dataloader import IEMOCAPDataset
 cp=Path('runs/causal/IEMOCAP/checkpoints/IEMOCAP/best_seed_0.pt')
 ck=torch.load(cp,map_location='cpu',weights_only=False);a=ck['args']
 model=CDCP(a,a.Dataset,a.temp,1024,342,1582,a.n_head,n_classes=6,hidden_dim=a.hidden_dim,n_speakers=2,dropout=a.dropout)
 model.load_state_dict(ck['model_state_dict'])
 ds=IEMOCAPDataset(train=False)
 for b in torch.utils.data.DataLoader(ds,batch_size=bs,collate_fn=ds.collate_fn):
  t,v,a,q,u,y=move(b[:-1],dev);batches.append((t,v,a,u,q.permute(1,0,2),u.sum(1).int().tolist()))
 def forward(b):return model(*b)[4]
elif name=='magtkd':
 cp=mag/'runs/iemocap_seed2025/test_peak.pt'
 ck=torch.load(cp,map_location='cpu',weights_only=False);cfg=ck['config']
 folder=mag/'code/MAGTKD/IEMOCAP'
 model=load_original(folder/'model.py',('transformers',))['Transformer_Based_Model'](SimpleNamespace(**cfg['args']))
 model.load_state_dict(ck['model'])
 ds=load_original(folder/'dataset.py')['IEMOCAP_Dataset'](Path(cfg['data']['test']['path']))
 for b in torch.utils.data.DataLoader(ds,batch_size=bs,collate_fn=ds.collate_fn):
  t,a,v,ak,vk,q,u,y=move(b[:-1],dev);batches.append((t,ak,v,u,q,u.sum(1).int().tolist()))
 def forward(b):return model(*b)[0]
else:
 model,raw,collate,info,forward=load(name,'iemocap',dev)
 cp=Path(info['checkpoint']);source=info['weight_source']
 rows,rec=select(raw,info['raw_format'],1623)
 assert len(rows)==len(raw) and all(x['selected_length']==x['original_length'] for x in rec)
 for i in range(0,len(rows),bs):
  b=move(collate(rows[i:i+bs]),dev)
  if name!='ada2i':
   b=Batch(b);b.lengths=[x['selected_length'] for x in rec[i:i+bs]]
  batches.append(b)
model.to(dev).eval()
record=dict(model=name,mode=mode,parameters=sum(p.numel() for p in model.parameters()),batch=bs,torch=torch.__version__,source=source,sha=sha(cp) if cp.is_file() else None,script=sha(Path(__file__).resolve()),device=dev)
def check(b,out):
 if name not in ('mixer','cdcp','magtkd'):return verify_output(name,b,out)['valid_predictions']
 u=b['umask'] if name=='mixer' else b[3]
 assert out.shape[:2]==u.shape and out.size(-1)==6 and torch.isfinite(out).all()
 return int(u.sum())
with torch.inference_mode():
 record['valid']=[check(b,forward(b)) for b in batches]
assert sum(record['valid'])==1623
if mode=='cpu':
 with torch.inference_mode():
  for _ in range(2):
   for b in batches:forward(b)
  ms=[]
  for i in range(7):
   t=time.perf_counter()
   for b in batches:forward(b)
   ms.append(1000*(time.perf_counter()-t))
 record.update(raw_ms=ms,ms=statistics.median(ms)/1623)
else:
 counts=[]
 for b in batches:
  seed()
  with torch.no_grad():ref=forward(b)
  seed()
  with torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False),Count() as c:out=forward(b)
  assert check(b,out)==check(b,ref)
  assert not any('mkldnn_rnn' in k or 'native_multi_head_attention' in k for k in c.ops)
  counts.append(c.get_total_flops());del out,ref
 record.update(flops=counts,mflops=sum(counts)/1623e6)
print(record)
(dest/f'{name}_{mode}.json').write_text(json.dumps(record,indent=2))
