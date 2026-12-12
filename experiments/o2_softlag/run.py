import argparse
import json
import os
from pathlib import Path
import sys

import torch
from prepare import base, sha

sys.path.insert(0, str(Path('code').resolve()))
from dialogue_mixer.model import MixerConfig, build_model
from dialogue_mixer.train import run_training, evaluate, CSSDialogueDataset, DataLoader, collate_dialogues


def read(p):
    return json.loads(p.read_text())


def check(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    c = MixerConfig(**cfg['model'])
    m = build_model(c)
    assert sum(p.numel() for p in m.parameters()) == cfg['parameter_count']+36+1536
    for block in m.blocks:
        layer = block.modality.eval()
        x = torch.randn(2,6,3,256)
        a = torch.ones(2,6,3,dtype=torch.bool)
        a[0,1,1] = False
        a[1,4:] = False
        out, w = layer(x,a,None)
        v = layer.value(layer.norm(x)*a[...,None])
        ref = (x+w@v)*a[...,None]
        assert torch.equal(ref,out)
        out.square().mean().backward()
        assert torch.isfinite(layer.lag.grad).all() and (layer.lag.grad!=0).all()
        opt = torch.optim.SGD([layer.lag],lr=1)
        opt.step()
        assert (layer.lag!=0).all()
        assert layer.lag_gate.grad.abs().sum()==0
        layer(x,a,None)[0].square().sum().backward()
        assert torch.isfinite(layer.lag_gate.grad).all() and layer.lag_gate.grad.abs().sum()>0
        with torch.no_grad():
            layer.lag_gate.normal_(0, 0.05)
            gains=2*torch.sigmoid(layer.norm(x) @ layer.lag_gate.T)
            layer.lag.copy_(torch.randn_like(layer.lag))
            out = layer(x,a,None)[0]
            for k in range(1,4):
                for e,(dst,src) in enumerate((i,j) for i in range(3) for j in range(3) if i!=j):
                    ref[:,k:,dst] += gains[:,k:,dst,k-1,None]*layer.lag[k-1,e]*v[:,:-k,src]*a[:,k:,dst,None]
            torch.testing.assert_close(out,ref,atol=2e-6,rtol=1e-5)
            print("prefix error", (layer(x[:,:3],a[:,:3],None)[0]-out[:,:3]).abs().max().item())
            torch.testing.assert_close(layer(x[:,:3],a[:,:3],None)[0],out[:,:3],atol=2e-6,rtol=1e-5)
            x[:,3:]=torch.randn_like(x[:,3:])
            assert torch.equal(layer(x,a,None)[0][:,:3],out[:,:3])
    print('checked',c.dataset)


if __name__=='__main__':
    for key in sys.argv[1:]:
        old=base/'runs'/key.removeprefix('check_')
        cfg=read(old/'config.json')
        if key.startswith('check_'):
            check(cfg)
            continue
        dest=Path('runs')/key
        args=argparse.Namespace(**cfg['training'])
        args.output=str(dest.resolve())
        assert sha(Path(args.pickle))==cfg['pickle_sha256']
        c=MixerConfig(**cfg['model'])
        assert c.causal and c.block_order=='O2' and c.static_groups==1 and not args.class_weight
        args.gate_mode="2sigmoid_per_target_per_lag"
        run_training(args,c)
        actual=read(dest/'config.json')
        assert actual['parameter_count']==cfg['parameter_count']+36+1536
        for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
            assert cfg[k]==actual[k]
        saved=torch.load(dest/'best_test.pt',map_location='cpu')
        model=build_model(c).cuda().eval()
        model.load_state_dict(saved['model'],strict=True)
        test=CSSDialogueDataset(args.pickle,args.dataset,'test',dialogue_ids=cfg['test_dialogue_ids'])
        metrics=evaluate(model,DataLoader(test,batch_size=args.batch_size,collate_fn=collate_dialogues),torch.device('cuda'))
        assert metrics==read(dest/'best_test_predictions.json')
        weights=[b.modality.lag.detach().tolist() for b in model.blocks]
        assert all(torch.isfinite(b.modality.lag).all() and (b.modality.lag!=0).all() for b in model.blocks)
        norms=[b.modality.lag_gate.detach().norm(dim=1).tolist() for b in model.blocks]
        assert all(0 < n < float("inf") for row in norms for n in row)
        audit=dict(gate_norms=norms,gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__,source=actual['source_commit'],
                   checkpoint=sha(dest/'best_test.pt'),weights=weights,reloaded=True,parameters=actual['parameter_count'])
        (dest/'verify.json').write_text(json.dumps(audit,indent=2)+'\n')
