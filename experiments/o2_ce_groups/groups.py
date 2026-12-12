"""Full O2 CE gradients by paired text-only/full prediction outcome."""
import json, os, subprocess
from pathlib import Path
import torch
import torch.nn.functional as F
from replay import (base,sha,CSSDialogueDataset,DataLoader,collate_dialogues,
                    MixerConfig,build_model,validate_biggpu_devices)
from dialogue_mixer.train import move_batch,evaluate

def read(p):
    return json.loads(p.read_text())

def run(ds,seed):
    folder=base/f'runs/{ds}_O2_seed{seed}'
    c=read(folder/'config.json')
    digest=sha(folder/'best_test.pt')
    assert digest==read(folder/'verification.json')['checkpoint_sha256']
    for name,h in c['source_sha256'].items():
        assert sha(base/'code/dialogue_mixer'/name)==h
    path=c['training']['pickle']
    assert sha(path)==c['pickle_sha256']
    cfg=MixerConfig(**c['model'])
    assert cfg.block_order=='O2' and cfg.causal and not c['training']['class_weight']
    net=build_model(cfg).cuda().eval()
    net.load_state_dict(torch.load(folder/'best_test.pt',map_location='cpu')['model'],strict=True)
    def loader(split):
        data=CSSDialogueDataset(path,ds,split,dialogue_ids=c[split+'_dialogue_ids'])
        return DataLoader(data,batch_size=32,shuffle=split=='train',generator=torch.Generator().manual_seed(2025),collate_fn=collate_dialogues)
    assert evaluate(net,loader('test'),torch.device('cuda'))==read(folder/'best_test_predictions.json')
    params=[p for b in net.blocks for p in (b.modality.mixer.weight,b.modality.value.weight)]
    keys=['M1off','M1value','M2off','M2value']
    def vec(i,g):
        return g.flatten() if i%2 else g[~torch.eye(3,dtype=torch.bool,device=g.device)]
    names=['both_correct','rescued','hurt','both_wrong']
    results=dict(ds=ds,seed=seed,checkpoint=digest,epoch=read(folder/'best_test_metrics.json')['epoch'],
                 gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,groups=names,train=[],test=[])
    totals={k:0 for k in keys}
    for split in ['train','test']:
        for raw in loader(split):
            b=move_batch(raw,'cuda')
            v=b['umask'].bool()
            y=b['labels'][v]
            with torch.set_grad_enabled(split=='train'):
                out=net(b)
                z=out['logits'][v]
                ce=F.cross_entropy(z,y,reduction='none')
            with torch.no_grad():
                text=out['physical_available'].clone()
                text[:,:,1:]=False
                assert text[:,:,0].equal(v)
                t=net(b,dropped_available_override=text)['logits'][v]
                g=2*(z.argmax(-1)!=y).long()+(t.argmax(-1)!=y).long()
                masks=g[None]==torch.arange(4,device='cuda')[:,None]
                err=(z.softmax(-1)-F.one_hot(y,z.shape[-1])).norm(dim=1)
                s=masks.double()@torch.stack([torch.ones_like(ce),ce,err],1).double()
                record=dict(n=s[:,0].tolist(),ce=s[:,1].tolist(),error_norm=s[:,2].tolist())
            if split=='train':
                parts=[torch.autograd.grad(ce[m].sum(),params,retain_graph=True) for m in masks]
                direct=torch.autograd.grad(ce.sum(),params)
                record['grad']={}
                for i,k in enumerate(keys):
                    a=torch.stack([vec(i,x[i]) for x in parts]).double()
                    ref=vec(i,direct[i]).double()
                    error=((a.sum(0)-ref).norm()/ref.norm().clamp_min(1e-12)).item()
                    assert error<1e-4 and torch.isfinite(a).all()
                    totals[k]=totals[k]+a
                    record['grad'][k]=dict(gram=(a@a.T).tolist(),error=error)
            results[split].append(record)
    results['total_gram']={k:(a@a.T).tolist() for k,a in totals.items()}
    Path(f'{ds}_{seed}.json').write_text(json.dumps(results,indent=1)+'\n')
    print(ds,seed,'ok',flush=True)

if __name__=='__main__':
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    validate_biggpu_devices(os.environ['CUDA_VISIBLE_DEVICES'],inventory)
    torch.set_num_threads(1)
    for ds in ('iemocap','meld'):
        for seed in (0,1,42):
            run(ds,seed)
