"""One first-block edge at one source turn per dialogue. No training."""
import os
import json
import subprocess
from itertools import permutations
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import f1_score
from replay import (base, sha, CSSDialogueDataset, DataLoader, collate_dialogues,
                    MixerConfig, build_model, validate_biggpu_devices)
from dialogue_mixer.model import MODALITIES


@torch.inference_mode()
def run(ds, seed):
    root = base/'runs'/f'{ds}_O2_seed{seed}'
    cfg = json.loads((root/'config.json').read_text())
    ck = root/'best_test.pt'
    assert sha(ck) == json.loads((root/'verification.json').read_text())['checkpoint_sha256']
    for name, digest in cfg['source_sha256'].items():
        assert sha(base/'code'/'dialogue_mixer'/name) == digest
    data = cfg['training']['pickle']
    assert sha(data) == cfg['pickle_sha256']
    test = CSSDialogueDataset(data, ds, 'test', dialogue_ids=cfg['test_dialogue_ids'])
    c = MixerConfig(**cfg['model'])
    assert c.block_order=='O2' and c.layers==2 and c.causal and c.modality_mixing_mode=='static'
    assert ''.join(MODALITIES)=='tav'
    model = build_model(c).cuda().eval()
    model.load_state_dict(torch.load(ck,map_location='cpu')['model'], strict=True)
    m = model.blocks[0].modality
    assert m.groups==1
    rows, labels, preds = [], [], []
    for raw in DataLoader(test, batch_size=32, collate_fn=collate_dialogues):
        batch = {k:raw[k].cuda() for k in ('t','a','v','qmask','umask','labels')}
        valid = batch['umask']
        out = model(batch)
        z = out['logits']
        avail = out['available']
        y = batch['labels'].clamp_min(0)
        p = z.argmax(-1)
        speaker = batch['qmask'].float().argmax(-1)
        assert speaker.shape==valid.shape
        def margin(logits):
            true = torch.nn.functional.one_hot(y,z.size(-1)).bool()
            return logits.gather(-1,y[...,None]).squeeze(-1)-logits.masked_fill(true,-torch.inf).amax(-1)
        ref = margin(z)
        labels.extend(y[valid].tolist())
        preds.extend(p[valid].tolist())
        t = torch.arange(valid.size(1),device=z.device)[None,:].expand_as(valid)
        indices = valid.long().flatten().cumsum(0).reshape_as(valid)+len(labels)-valid.sum()-1
        for s,d in permutations(range(3),2):
            def cut(mod,args,result):
                value, available, _ = args
                route = result[1].clone()
                route[:,j,d,s] = 0
                update = route @ mod.value(mod.norm(value)*available.unsqueeze(-1))
                return (value+update)*available.unsqueeze(-1), route
            handle = m.register_forward_hook(cut)
            check = []
            for j in range(valid.size(1)):
                alt = model(batch)
                zz = alt['logits']
                expected = out['routes'].clone()
                expected[0,:,j,d,s] = 0
                check.append(torch.stack([(zz[:,:j]==z[:,:j]).all(),torch.isfinite(zz).all(),
                                          (expected==alt['routes']).all(),(avail==alt['available']).all()]))
                eligible = valid & (t>=j) & (avail[:,j,s] & avail[:,j,d])[:,None]
                same = speaker==speaker[:,j,None]
                delta = (zz-z).abs().amax(-1)
                a = torch.stack([indices,t-j,same,y,p,zz.argmax(-1),ref-margin(zz),delta],-1)[eligible]
                rows.append(torch.cat([torch.full_like(a[:,:1],3*s+d),a],1))
            handle.remove()
            assert torch.stack(check).all()
        assert torch.equal(model(batch)['logits'],z)
    saved = json.loads((root/'best_test_predictions.json').read_text())
    assert labels==saved['labels'] and preds==saved['predictions']
    wf = f1_score(labels,preds,average='weighted')
    assert abs(wf-saved['weighted_f1'])<1e-9
    name = f'{ds}_{seed}'
    a = torch.cat(rows).cpu().numpy()
    np.savez_compressed(name+'.npz',rows=a,y=labels,p=preds)
    print(name,wf,len(a),flush=True)
    return dict(dataset=ds,seed=seed,checkpoint=sha(ck),data=sha(data),config=sha(root/'config.json'),
                wf1=wf,n=len(labels),pairs=len(a),output=sha(name+'.npz'))


if __name__=='__main__':
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    validate_biggpu_devices(gpu,subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    audit=dict(server='biggpu',gpu=gpu,torch=torch.__version__,script=sha(__file__),replay=sha('replay.py'),
               source=(base/'source_commit.txt').read_text().strip(),runs=[])
    for dataset in ('iemocap','meld'):
        for seed in (0,1,42):
            audit['runs'].append(run(dataset,seed))
            Path('lag_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
