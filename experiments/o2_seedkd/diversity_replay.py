"""Private O2 generation replay, CPU only."""
from pathlib import Path

import torch
import kd
from generations import GROUPS, first


@torch.no_grad()
def replay():
    torch.set_num_threads(2)
    cfg = kd.read(Path('source/base/iemocap_O2_seed0/config.json'))
    for split in ('train', 'test'):
        orig = torch.load(f'source/evidence/iemocap_{split}.pt',map_location='cpu',weights_only=True)
        y = orig['y']
        for g in ('T3','P01','P02','P12'):
            seeds = GROUPS[g]
            base = Path('multi_retry')/g
            preds = []
            for s in seeds:
                key = f'iemocap_O2_seed{s}'
                path = first(g,s)/key
                assert kd.digest(path/'best_test.pt')==kd.read(base/'iemocap.json')['teachers'][str(s)]
                meta = kd.read(path/'config.json')
                for k in ('model','classes','pickle_sha256','train_dialogue_ids','test_dialogue_ids','source_sha256'):
                    assert cfg[k]==meta[k]
                model = kd.reload_model(cfg,path/'best_test.pt')
                probabilities, labels = [], []
                for batch in kd.loader(cfg,split):
                    mask = batch['umask']
                    probabilities.append(model(batch)['logits'][mask].softmax(-1))
                    labels.append(batch['labels'][mask])
                p = torch.cat(probabilities)
                assert torch.equal(y,torch.cat(labels))
                if split=='test':
                    assert p.argmax(1).tolist()==kd.read(path/'best_test_predictions.json')['predictions']
                preds.append(p)
            old = orig['p'][:,[kd.SEEDS.index(s) for s in seeds]]
            new = torch.stack(preds,1)
            if split=='train':
                for tensor, folder in ((old,first(g,seeds[0]).parent),(new,base)):
                    cache = torch.load(folder/'iemocap.pt',map_location='cpu',weights_only=False)
                    q, target = zip(*(cache[i] for i in cfg['train_dialogue_ids']))
                    torch.testing.assert_close(torch.cat(q),tensor.mean(1))
                    assert torch.equal(torch.cat(target),y)
            else:
                for j,s in enumerate(seeds):
                    ref=kd.read(Path('source/base')/f'iemocap_O2_seed{s}/best_test_predictions.json')
                    assert old[:,j].argmax(1).tolist()==ref['predictions']
            torch.save((old,new,y), f'diversity/{split}_{g}.pt')
            print(split,g,len(y),'verified',flush=True)


if __name__=='__main__':
    replay()
