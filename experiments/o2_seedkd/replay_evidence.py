"""CPU-only extraction. Keep per-utterance arrays on the experiment server."""
from pathlib import Path
import torch
from kd import SEEDS, read, setup, digest, reload_model, loader
from dialogue_mixer.model import MODALITIES


@torch.no_grad()
def replay(ds):
    assert tuple(MODALITIES) == tuple('tav')
    cfg = setup(ds, 0)
    models, caches = [], []
    for seed in SEEDS:
        path = Path('base') / f'{ds}_O2_seed{seed}' / 'best_test.pt'
        other = setup(ds, seed)
        for k in ('model','classes','test_dialogue_ids','train_dialogue_ids','pickle_sha256'):
            assert cfg[k] == other[k]
        models.append(reload_model(cfg,path))
        assert digest(path) == read(Path('multi')/f'{ds}.json')['teachers'][str(seed)]
    for folder in ['s0','s1','s42','multi']:
        path = Path(folder)/f'{ds}.pt'
        assert digest(path) == read(path.with_suffix('.json'))['cache']
        caches.append(torch.load(path,map_location='cpu',weights_only=False))
    for split in ['train','test']:
        collected = []
        for batch in loader(cfg,split):
            mask = batch['umask']
            y = batch['labels'][mask]
            probs, slots = [], []
            for model in models:
                output = model(batch)
                z = output['logits'][mask]
                x = output['fused'][mask].reshape(len(y),3,-1)
                w = model.classifier.weight.reshape(z.size(1),3,-1)
                evidence = torch.einsum('nmd,cmd->nmc',x,w)
                torch.testing.assert_close(evidence.sum(1)+model.classifier.bias,z,atol=2e-5,rtol=1e-5)
                assert not evidence[~output['available'][mask]].any()
                probs.append(z.softmax(-1))
                slots.append(evidence)
            p = torch.stack(probs,1)
            if split == 'train':
                for saved, actual in zip(caches,probs+[p.mean(1)]):
                    pred, labels = zip(*(saved[k] for k in batch['dialogue_ids']))
                    assert torch.equal(torch.cat(labels),y)
                    torch.testing.assert_close(torch.cat(pred),actual)
            collected.append((p,torch.stack(slots,1),y,output['available'][mask]))
        p, slots, y, available = map(torch.cat, zip(*collected))
        bundle = dict(p=p,slots=slots,y=y,available=available)
        if split=='test':
            for mode in ['base','single','multi']:
                preds=[]
                for seed in SEEDS:
                    folder=dict(base='base',single=f's{seed}/runs',multi='multi/runs')[mode]
                    d=Path(folder)/f'{ds}_O2_seed{seed}'
                    assert read(d/'config.json')['test_dialogue_ids']==cfg['test_dialogue_ids']
                    ref=read(d/'best_test_predictions.json')
                    assert ref['labels']==y.tolist()
                    preds.append(torch.tensor(ref['predictions']))
                bundle[mode]=torch.stack(preds,1)
            assert torch.equal(bundle['base'],p.argmax(-1))
        torch.save(bundle,Path('evidence')/f'{ds}_{split}.pt')
        print(ds,split,len(y),'verified',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for dataset in ('iemocap','meld'):
        replay(dataset)
