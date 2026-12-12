"""Evaluate directed edge deletions on frozen IEMOCAP O2 test dialogues."""
import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from sklearn.metrics import f1_score
from replay import (base, sha, CSSDialogueDataset, DataLoader, collate_dialogues,
                    MixerConfig, build_model, validate_biggpu_devices)
from dialogue_mixer.model import MODALITIES


@torch.inference_mode()
def evaluate(seed, split_ta=False, split_other=False):
    run = base/'runs'/f'iemocap_O2_seed{seed}'
    cfg = json.loads((run/'config.json').read_text())
    checkpoint = run/'best_test.pt'
    digest = sha(checkpoint)
    assert digest == json.loads((run/'verification.json').read_text())['checkpoint_sha256']
    for fn, expected in cfg['source_sha256'].items():
        assert sha(base/'code'/'dialogue_mixer'/fn) == expected
    data = cfg['training']['pickle']
    assert sha(data) == cfg['pickle_sha256']
    test = CSSDialogueDataset(data,'iemocap','test',dialogue_ids=cfg['test_dialogue_ids'])
    assert len(test)==31 and ''.join(MODALITIES)=='tav'
    raw = next(iter(DataLoader(test,batch_size=32,collate_fn=collate_dialogues)))
    batch = {k:raw[k].cuda() for k in ('t','a','v','qmask','umask','labels')}
    valid = batch['umask']
    y = batch['labels'][valid].cpu().numpy()
    c = MixerConfig(**cfg['model'])
    assert c.block_order=='O2' and c.layers==2 and c.modality_mixing_mode=='static'
    model = build_model(c).cuda().eval()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu')['model'],strict=True)
    weights = [block.modality.mixer.weight for block in model.blocks]
    originals = [w.clone() for w in weights]
    ref = model(batch)
    z = ref['logits'][valid]
    p = z.argmax(1).cpu().numpy()
    saved = json.loads((run/'best_test_predictions.json').read_text())
    assert y.tolist()==saved['labels'] and p.tolist()==saved['predictions']
    assert abs(f1_score(y,p,average='weighted')-saved['weighted_f1'])<1e-10
    cuts = {}
    cases = [(0,1,(0,)), (0,1,(1,))] if split_ta else [
        (src,dst,(0,1)) for src,dst in permutations(range(3),2)]
    if split_other:
        cases = [(s,d,(l,)) for s,d,_ in cases if (s,d)!=(0,1) for l in (0,1)]
    for src,dst,layers in cases:
        edge = 'TAV'[src]+'->'+'TAV'[dst]
        if len(layers)==1:
            edge += f"_B{layers[0]+1}"
        for layer in layers:
            weights[layer][dst,src]=0
        out = model(batch)
        expected = ref['routes'].clone()
        for layer in layers:
            expected[layer,...,dst,src]=0
        assert torch.equal(out['routes'],expected) and not torch.equal(expected,ref['routes'])
        assert torch.equal(out['available'],ref['available']) and torch.isfinite(out['logits']).all()
        pred = out['logits'][valid].argmax(1).cpu().numpy()
        cuts[edge] = dict(weights=[w[dst,src].item() for w in originals],
                          changes=[[int(i),int(pred[i])] for i in np.flatnonzero(p!=pred)],
                          wf1=f1_score(y,pred,average='weighted'))
        for w,orig in zip(weights,originals):
            w.copy_(orig)
    assert torch.equal(model(batch)['logits'][valid],z)
    print(seed, saved['weighted_f1'], [(k,round(v['wf1'],5)) for k,v in cuts.items()],flush=True)
    return dict(seed=seed,checkpoint=digest,config=sha(run/'config.json'),data=cfg['pickle_sha256'],
                wf1=saved['weighted_f1'],lengths=valid.sum(1).tolist(),cuts=cuts)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--split-ta",action="store_true")
    group.add_argument("--split-other",action="store_true")
    args = parser.parse_args()
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    validate_biggpu_devices(gpu,subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    result=dict(server='biggpu',gpu=gpu,torch=torch.__version__,script=sha(__file__),
                source=(base/'source_commit.txt').read_text().strip(),
                runs=[evaluate(s,args.split_ta,args.split_other) for s in (0,1,42)])
    target = "other_layers.json" if args.split_other else ("ta_layers.json" if args.split_ta else "edges.json")
    Path(target).write_text(json.dumps(result,indent=1)+'\n')
