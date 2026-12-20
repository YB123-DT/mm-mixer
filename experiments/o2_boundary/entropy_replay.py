"""CPU replay from a sibling of the archived runs."""
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score

root=Path('..')
matched=root/'O2_Matched_20261215'
sys.path[:0]=[str(matched/'iemocap_K7_0/code'),str(root/'O2_M3E_20261214'),str(matched)]
import kd
from experiments.o2_m3ed import run as m

@torch.no_grad()
def replay(ds):
    archive=root/'O2_Diagnostic_1218'
    ref=np.load(archive/(ds+'.npz'))
    if ds=='f4':
        data=Path('/data2/yb/datasets/M3ED/official')
        cfg=kd.read(root/'O2_M3ED_F4Peak_20261214/peak1.0_0/config.json')
        assert kd.digest(data/cfg['pickle'])==cfg['sha256']
        rows=m.load(data,data/cfg['pickle'])['test']
        y=torch.cat([r[-1] for r in rows.values()]).numpy()
        np.testing.assert_array_equal([len(r[-1]) for r in rows.values()],ref['lengths'])
    else:
        batches=list(kd.loader(kd.read(root/'O2_KDHigh_20261213'/ds/f'base/{ds}_O2_seed0/config.json'),'test'))
        y=torch.cat([b['labels'][b['umask']] for b in batches]).numpy()
    np.testing.assert_array_equal(y,ref['y'])
    out={}
    for mode in ['K4','K7','K5']:
        folder=matched if mode=='K7' else root/'O2_Shuffle_20261214'
        if ds=='meld': folder=root/('O2_BoundaryK7_1220' if mode=='K7' else 'O2_Candidate_20261214')
        group=[]
        for seed in [0,1,42]:
            d=folder/f'{ds}_{mode}_{seed}'
            if ds=='meld' and mode=='K7': assert (d/'verified').is_file()
            if ds=='f4':
                net=m.O2('m3ed')
                net.load_state_dict(torch.load(d/'best.pt',weights_only=True,map_location='cpu'))
                p=torch.cat(list(m.cache([net.eval()],rows,'cpu').values()),1)[0].numpy()
                score=kd.read(d/'verified.json')['val_selected']
            else:
                d=d/f'runs/{ds}_O2_seed{seed}'
                net=kd.reload_model(kd.read(d/'config.json'),d/'best_test.pt')
                p=torch.cat([net(b)['logits'][b['umask']].softmax(-1) for b in batches]).numpy()
                old=kd.read(d/'best_test_predictions.json')
                np.testing.assert_array_equal(old['labels'],y)
                np.testing.assert_array_equal(old['predictions'],p.argmax(1))
                score=100*old['weighted_f1']
            np.testing.assert_allclose(100*f1_score(y,p.argmax(1),average='weighted'),score,atol=1e-6)
            print(ds,mode,seed,score,flush=True)
            group.append(p)
        out[mode]=np.stack(group)
    np.savez(ds+'_entropy.npz',**out)

for ds in sys.argv[1:]:
    replay(ds)
