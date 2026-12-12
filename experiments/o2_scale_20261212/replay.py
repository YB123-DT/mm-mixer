"""Run on biggpu next to the frozen block-order archive."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

base = Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211')
sys.path.insert(0, str(base / 'code'))
from dialogue_mixer.data import CSSDialogueDataset, collate_dialogues
from dialogue_mixer.model import MixerConfig, build_model
from dialogue_mixer.train import validate_biggpu_devices


def sha(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
        return h.hexdigest()


@torch.inference_mode()
def replay(ds, seed, data):
    name = f'{ds}_O2_seed{seed}'
    run = base / 'runs' / name
    cfg = json.loads((run/'config.json').read_text())
    v = json.loads((run/'verification.json').read_text())
    assert sha(run/'best_test.pt') == v['checkpoint_sha256']
    for fn, digest in cfg['source_sha256'].items():
        assert sha(base/'code'/'dialogue_mixer'/fn) == digest
    key = (cfg['pickle_sha256'], tuple(cfg['test_dialogue_ids']))
    if key not in data:
        assert sha(cfg['training']['pickle']) == key[0]
        data[key] = CSSDialogueDataset(cfg['training']['pickle'], ds, 'test', dialogue_ids=list(key[1]))
    c = MixerConfig(**cfg['model'])
    assert c.block_order == 'O2' and c.layers == 2 and c.fusion_mode == 'concat' and c.causal
    model = build_model(c).cuda().eval()
    state = torch.load(run/'best_test.pt', map_location='cpu')
    model.load_state_dict(state['model'], strict=True)
    captured = []
    for block in model.blocks:
        block.modality.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    w = model.classifier.weight.double().reshape(-1, 3, 256)
    b = model.classifier.bias.double()
    chunks = []
    for raw in DataLoader(data[key], batch_size=32, collate_fn=collate_dialogues):
        batch = {k: raw[k].cuda() for k in ('t','a','v','qmask','umask','labels')}
        valid = batch['umask']
        captured.clear()
        out = model(batch)
        assert len(captured) == 2
        h = out['hidden'][valid].double()
        assert torch.equal(h.flatten(1), out['fused'][valid].double())
        a = out['physical_available'][valid]
        norms = torch.stack([x[valid].double().norm(dim=-1) for x in captured]+[h.norm(dim=-1)], 1)
        assert (norms.transpose(1,2)[~a] == 0).all()
        part = torch.einsum('nmd,cmd->ncm',h,w)
        ids = np.repeat(np.array(raw['dialogue_ids'], dtype=str), valid.sum(1).cpu().numpy())
        chunks.append(dict(ids=ids, y=batch['labels'][valid].cpu(), a=a.cpu(), norms=norms.cpu(),
                           part=part.cpu(), z=out['logits'][valid].double().cpu()))
    arr = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    saved = json.loads((run/'best_test_predictions.json').read_text())
    assert arr['y'].tolist() == saved['labels'] and arr['z'].argmax(1).tolist() == saved['predictions']
    err = abs(arr['part'].sum(2)+b.cpu().numpy()-arr['z']).max()
    assert err < 1e-4
    path = name+'.npz'
    np.savez_compressed(path, **arr, gram=(w.flatten(1)@w.flatten(1).T).cpu(),
                        wn=w.norm(dim=2).cpu(), bias=b.cpu(), classes=cfg['classes'])
    print(name, len(arr['y']), err, flush=True)
    return dict(run=str(run), seed=seed, dataset=ds, config=sha(run/'config.json'),
                checkpoint=v['checkpoint_sha256'], data=key[0], epoch=state['epoch'],
                wf1=saved['weighted_f1'], exact_labels_predictions=True, n=len(arr['y']),
                max_logit_error=float(err), export=sha(path))


if __name__ == '__main__':
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    validate_biggpu_devices(gpu, subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
    torch.set_num_threads(1)
    data = {}
    runs = [replay(ds,s,data) for ds in ('iemocap','meld') for s in (0,1,42)]
    Path('audit.json').write_text(json.dumps(dict(server='biggpu', gpu=gpu, torch=torch.__version__,
        source=(base/'source_commit.txt').read_text().strip(), script=sha(__file__), runs=runs), indent=2)+'\n')
