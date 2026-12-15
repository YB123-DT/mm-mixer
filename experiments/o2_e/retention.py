"""Replay frozen students against the probability-mean teachers on test only."""
from pathlib import Path
import csv
import hashlib

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import f1_score
import torch

import kd
from experiments.o2_m3ed import run as m

modes = ['mean','K4','K7','K6','K5']
base = Path('../O2_KDHigh_20261213/iemocap/T1_A1')
fbase = Path('../O2_M3ED_F4Peak_20261214')
archive = Path('../O2_Shuffle_20261214')
matched = Path('../O2_Matched_20261215')


def job(ds,mode,s):
    if mode=='mean':
        return base if ds=='iemocap' else fbase/f'peak1.0_{s}'
    return (matched if mode=='K7' else archive)/f'{ds}_{mode}_{s}'


def compare(p,q,y):
    mask = np.arange(p.shape[1])[None,:]!=y[:,None]
    a,b = [v[mask].reshape(len(y),-1) for v in (p,q)]
    assert all((np.sort(v,axis=1)[:,-1]>np.sort(v,axis=1)[:,-2]).all() for v in (a,b))
    hit = a.argmax(1)==b.argmax(1)
    def ranks(x):
        r = rankdata(x,axis=1)
        r -= r.mean(1,keepdims=True)
        return r/np.linalg.norm(r,axis=1,keepdims=True)
    corr = (ranks(a)*ranks(b)).sum(1)
    assert np.isfinite(corr).all()
    np.testing.assert_allclose(corr[:5],[spearmanr(x,z).statistic for x,z in zip(a[:5],b[:5])],atol=1e-10)
    ok = p.argmax(1)==y
    right = q.argmax(1)==y
    return [100*hit.mean(),corr.mean(),100*f1_score(y,q.argmax(1),average='weighted'),
            100*right.mean(),100*hit[ok].mean(),100*hit[~ok].mean(),
            100*right[ok].mean(),100*right[~ok].mean(),100*ok.mean()]


@torch.no_grad()
def run(ds,writer):
    if ds=='iemocap':
        cfg = kd.read(base/'base/iemocap_O2_seed0/config.json')
        data = list(kd.loader(cfg,'test'))
        y = torch.cat([b['labels'][b['umask']] for b in data]).numpy()
        def infer(folder):
            net = kd.reload_model(cfg,folder/'best_test.pt')
            q = torch.cat([net(b)['logits'][b['umask']].softmax(-1) for b in data]).numpy()
            old = kd.read(folder/'best_test_predictions.json')
            assert np.array_equal(old['labels'],y) and np.array_equal(old['predictions'],q.argmax(1))
            return q
        teacher = []
        for s in kd.SEEDS:
            folder = base/f'base/iemocap_O2_seed{s}'
            assert kd.digest(folder/'best_test.pt')==kd.read(base/'iemocap.json')['teachers'][str(s)]
            teacher.append(infer(folder))
        ref = np.mean(teacher,axis=0)
    else:
        root = Path('/data2/yb/datasets/M3ED/official')
        cfg = kd.read(fbase/'peak1.0_0/config.json')
        assert kd.digest(root/cfg['pickle'])==cfg['sha256']
        rows = m.load(root,root/cfg['pickle'])
        y = torch.cat([r[-1] for r in rows['test'].values()]).numpy()
        def load(path):
            net = m.O2('m3ed')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            return net.eval().cuda()
        def predict(nets,split):
            return torch.cat(list(m.cache(nets,rows[split],'cuda').values()),1).numpy()
        teachers = [load(Path(f'../O2_M3ED_20261213/f4/ce_{s}/best.pt')) for s in kd.SEEDS]
        assert hashlib.sha256(predict(teachers,'train').tobytes()).hexdigest()==cfg['target_sha256']
        ref = predict(teachers,'test').mean(0)
    for selection in (['peak'] if ds=='iemocap' else ['peak','val']):
        values = []
        for mode in modes:
            group = []
            for s in kd.SEEDS:
                folder = job(ds,mode,s)
                if ds=='iemocap':
                    q = infer(folder/f'runs/iemocap_O2_seed{s}')
                    expected = 100*kd.read(folder/f'runs/iemocap_O2_seed{s}/best_test_metrics.json')['weighted_f1']
                else:
                    q = predict([load(folder/('test_peak.pt' if selection=='peak' else 'best.pt'))],'test')[0]
                    expected = kd.read(folder/'verified.json')['wf1' if selection=='peak' else 'val_selected']
                result = compare(ref,q,y)
                np.testing.assert_allclose(result[2],expected,atol=1e-6)
                writer.writerow([ds,selection,mode,s,len(y),*result])
                group.append(result)
            values.append(group)
            print(ds,selection,mode,np.round(np.mean(group,axis=0),4),flush=True)
        v = np.array(values)
        if modes != ["mean","K4","K7","K6","K5"]:
            continue
        for col in (0,1):
            print('rho across 5 methods, means then seeds',col,
                  [round(spearmanr(x[:,col],x[:,2]).statistic,3) for x in [v.mean(1),*v.transpose(1,0,2)]])
            print('K4 minus K7',np.round(v[1,:,col]-v[2,:,col],4))


if __name__=='__main__':
    with open('retention.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('dataset selection mode seed n rival_agreement rank_spearman wf1 acc agree_teacher_correct agree_teacher_wrong acc_teacher_correct acc_teacher_wrong teacher_acc'.split())
        for ds in ('iemocap','f4'):
            run(ds,w)
