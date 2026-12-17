import os,sys,json,torch,numpy as np
from pathlib import Path
root=Path.cwd()
base=root.parent
sys.path.insert(0,str(base/'O2_ThreeViews_20261215'))
from three import mask_net
ds=sys.argv[1]
name='meld' if ds=='meldB' else ds
arc=base/'O2_KDHigh_20261213'/name
os.chdir(arc)
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
tr=kd.train
cfg=kd.setup(name,42)
out={}
for v in ['tav','tv','ta','av']:
    job=base/('O2_LOMOStudents_20261216' if ds=='meldB' else 'O2_LOMOBrier_20261216')/f'{ds}_{v}'
    keys=kd.read(job/'split.json')['calibration']
    net=kd.reload_model(cfg,job/'fit/best_test.pt')
    if v!='tav':mask_net(net,v)
    data=tr.CSSDialogueDataset(cfg['training']['pickle'],name,'train',dialogue_ids=keys)
    with torch.no_grad():
        p=torch.cat([net(b)['logits'][b['umask']].softmax(-1) for b in tr.DataLoader(data,batch_size=32,collate_fn=tr.collate_dialogues)]).numpy()
    a=np.load(job/'private.npz')
    assert data.dialogue_ids==keys
    np.testing.assert_allclose(p[np.arange(len(p)),a['y']],a['p'],atol=2e-6)
    if out:assert keys==old and np.array_equal(a['y'],out['y'])
    old=keys
    out.update(y=a['y'],lengths=a['lengths'])
    out[v]=p
print(ds,len(p))
np.savez(root/f'{ds}.npz',**out)
