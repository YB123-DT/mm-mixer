"""Audit backend discrepancies by replaying on the original training GPU."""
import sys,os,json,torch
from pathlib import Path
root=Path.cwd()
ds,group,seed=sys.argv[1:]
arc=root.parent/'O2_KDHigh_20261213'/ds
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
torch.set_num_threads(1)
os.chdir(root/f'{ds}_{group}_{seed}')
assert os.environ['CUDA_VISIBLE_DEVICES']==kd.read(Path('job.json'))['uuid']
cfg=kd.setup(ds,int(seed))
d=Path(f'runs/{ds}_O2_seed{seed}')
net=kd.reload_model(cfg,d/'best_test.pt')
saved=kd.read(d/'best_test_predictions.json')
for device in ['cpu','cuda']:
    result=kd.train.evaluate(net.to(device),kd.loader(cfg,'test'),device)
    assert saved['labels']==result['labels']
    print(device,saved['weighted_f1'],result['weighted_f1'],sum(x!=y for x,y in zip(saved['predictions'],result['predictions'])),flush=True)
assert result==saved
h=kd.read(d/'history.json')
assert len(h)==(100 if ds=='iemocap' else 50) and max(v['weighted_f1'] for v in h)==saved['weighted_f1']
Path('verified.json').write_text(json.dumps(dict(peak=saved['weighted_f1']*100,epoch=kd.read(d/'best_test_metrics.json')['epoch'],backend='cuda')))
