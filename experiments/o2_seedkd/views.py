"""Test-only diagnostics for three CE teachers and three T=1, alpha=1 students."""
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path.cwd()
SEEDS = (0, 1, 42)
PAIRS = list(itertools.combinations(range(3), 2))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(ds):
    if ds in ('iemocap','meld'):
        os.chdir(ROOT.parent/'O2_KDHigh_20261213'/ds)
        sys.path[:0] = [str(Path.cwd()),str(Path.cwd()/'code')]
        import kd
        cfg = kd.setup(ds,0)
        data = list(kd.loader(cfg,'test'))
        for folder in ('base','T1_A1/runs'):
            for seed in SEEDS:
                d = Path(folder)/f'{ds}_O2_seed{seed}'
                c = read(d/'config.json')
                for k in ('model','test_dialogue_ids','classes','pickle_sha256'):
                    assert c[k]==cfg[k]
                if folder!='base':
                    assert c['training']['kd_alpha']==c['training']['kd_meta']['temperature']==1
                path = d/'best_test.pt'
                ref = read(d/'best_test_predictions.json')
                ref['epoch'] = read(d/'best_test_metrics.json')['epoch']
                yield kd.reload_model(cfg,path),data,ref,path
    else:
        from experiments.o2_m3ed.run import load, batches, O2
        base = ROOT.parent/'O2_M3ED_20261213'/ds
        root = Path('/data2/yb/datasets/M3ED/official')
        cfg = read(base/'config.json')
        assert cfg['temperature']==cfg['kd_weight']==1
        rows = load(root,root/cfg['pickle'])['test']
        data = [dict(b,labels=b['y']) for _,b in batches(rows,'cpu')]
        for mode in ('ce','kd'):
            for seed in SEEDS:
                d = base/f'{mode}_{seed}'
                path = d/'best.pt'
                net = O2('m3ed_is10' if ds=='f1' else 'm3ed')
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                r = read(d/'metrics.json')
                yield net.eval(),data,dict(epoch=r['epoch'],**r['test']),path


def cka(a,b):
    a,b = a-a.mean(0),b-b.mean(0)
    return ((a.T@b).square().sum()/((a.T@a).norm()*(b.T@b).norm())).item()


def wf(y,p):
    return 100*f1_score(y,p,average='weighted')


@torch.inference_mode()
def run(ds):
    probs, features, meta = [], [], []
    for net,data,ref,path in inputs(ds):
        rows = []
        hook = net.classifier.register_forward_pre_hook(lambda m,x: rows.append(x[0]))
        bank = []
        y = torch.cat([b['labels'][b['umask'].bool()] for b in data]).numpy()
        for remove in ('','t','a','v'):
            outs = []
            for b in data:
                batch = dict(b)
                if remove:
                    batch[remove] = torch.zeros_like(b[remove])
                    batch.pop('physical_available',None)
                out = net(batch)
                z = out['logits'] if isinstance(out,dict) else out
                outs.append(z[b['umask'].bool()].softmax(-1))
            if not remove:
                hook.remove()
                h = torch.cat([x[b['umask'].bool()] for x,b in zip(rows,data)]).double()
                assert len(rows)==len(data) and h.shape==(len(y),768)
                features.append(h)
            bank.append(torch.cat(outs).numpy())
        p = np.stack(bank)
        pred = p[0].argmax(-1)
        if 'predictions' in ref:
            assert np.array_equal(y,ref['labels']) and np.array_equal(pred,ref['predictions'])
        else:
            assert abs(wf(y,pred)-ref['wf1'])<1e-6
        probs.append(p)
        meta.append(dict(sha256=digest(path),epoch=ref['epoch']))
    result = dict(n=len(y),seeds=SEEDS,torch=torch.__version__,checkpoints=meta)
    for key,start in [('teacher',0),('student',3)]:
        ps = np.stack(probs[start:start+3])
        h = features[start:start+3]
        pred = ps.argmax(-1)
        ok = pred[:,0]==y
        mean_p = ps[:,0].mean(0).argmax(-1)
        full = np.array([wf(y,p[0]) for p in pred])
        drop = [[wf(y,p[0])-wf(y,v) for v in p[1:]] for p in pred]
        result[key] = dict(wf1=full.tolist(),ensemble=wf(y,mean_p),gain=wf(y,mean_p)-full.mean(),
            acc=100*ok.mean(),oracle=100*ok.any(0).mean(),all_wrong=int((~ok.any(0)).sum()),
            mixed=int((ok.any(0)&~ok.all(0)).sum()),ensemble_acc=100*(mean_p==y).mean(),
            error_jaccard=[float((~ok[i]&~ok[j]).sum()/(~ok[i]|~ok[j]).sum()) for i,j in PAIRS],
            cka=[cka(h[i],h[j]) for i,j in PAIRS],drop_tav=drop,
            flip_tav=(100*(pred[:,1:]!=pred[:,:1]).mean(-1)).tolist())
    correct = np.stack(probs)[:,0].argmax(-1)==y
    count = correct[:3].sum(0)
    result['by_teacher_correct_count'] = [
        dict(teachers=k,n=int((count==k).sum()),
             student_correct=correct[3:,count==k].sum(1).tolist(),
             net_per_student=float((correct[3:,count==k].sum()-k*(count==k).sum())/3))
        for k in range(4)]
    (ROOT/f'{ds}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(ds,'verified',len(y))


if __name__=='__main__':
    run(sys.argv[1])
