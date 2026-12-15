"""Replace only the third full-view teacher. Run from the isolated experiment root."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from run_gain import BASE, ROOT, digest, save

RAW = Path('/data2/yb/datasets/M3ED/official')


def restrict(batch, view):
    key, = set('tav') - set(view)
    out = dict(batch)
    out[key] = torch.zeros_like(batch[key])
    if 'physical_available' in out:
        out['physical_available'] = batch['physical_available'].clone()
        out['physical_available'][..., 'tav'.index(key)] = False
    return out


def mask_net(net, view):
    net.register_forward_pre_hook(lambda m, args: (restrict(args[0], view),))
    return net


def check(net, b, view):
    net.eval()
    key, = set('tav') - set(view)
    def logits(x):
        z = net(x)
        return z if torch.is_tensor(z) else z['logits']
    with torch.no_grad():
        torch.testing.assert_close(logits(b),logits(dict(b,**{key:torch.randn_like(b[key])})))
    net.train()
    opt = torch.optim.AdamW(net.parameters())
    valid = b['umask'].bool()
    z = logits(b)
    labels = b['y'] if 'y' in b else b['labels']
    loss = torch.nn.functional.cross_entropy(z[valid],labels[valid])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    w = net.classifier.weight.detach().clone()
    opt.step()
    assert not torch.equal(w,net.classifier.weight)


def targets(ds, keys, labels, special, full_path, special_path):
    length = list(map(len,labels))
    y = torch.cat(labels)
    ps = []
    hashes = []
    for seed in (0,1):
        f = np.load(BASE/'O2_Redundancy_20261215'/f'{ds}_{seed}_train.npz')
        assert np.array_equal(f['lengths'],length) and np.array_equal(f['y'],y.numpy())
        assert digest(full_path(seed)) == f['digest'].item()
        hashes.append(f['digest'].item())
        ps.append(torch.from_numpy(f['p'][:,0]))
    hashes.append(digest(special_path))
    assert len(set(hashes))==3 and len(set(keys))==len(keys)
    q = torch.stack([*ps,special]).mean(0)
    assert q.min()>=0 and len(q)==len(y)
    torch.testing.assert_close(q.sum(-1),torch.ones_like(q[:,0]))
    torch.save(dict(zip(keys,zip(q.split(length),labels))),'targets.pt')
    save('teachers.json',dict(teachers=hashes,cache=digest('targets.pt'),seeds=[0,1,42],
                              alpha=1.,temperature=1.,weights=[1/3]*3,n=len(y)))


def main(ds, view, role):
    torch.set_num_threads(1)
    assert ds in ('iemocap','meld','f1','f4') and view in ('tv','av','ta')
    prep = ROOT/f'{ds}_{view}_teacher'
    job = ROOT/f'{ds}_{view}_{role}'
    job.mkdir()
    os.chdir(job)
    seed = 42 if role in ('check','teacher') else int(role)
    assert seed in (0,1,42)
    student = role not in ('check','teacher')
    if student:
        assert (prep/'verified').exists()
        meta = json.loads((prep/'teachers.json').read_text())
        assert meta['cache']==digest(prep/'targets.pt')
        bank = torch.load(prep/'targets.pt',map_location='cpu',weights_only=False)
    save('job.json',dict(ds=ds,view=view,role=role,seed=seed,code=digest(__file__),
                         gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=str(torch.__version__),
                         cuda=torch.version.cuda))
    if ds.startswith('f'):
        from experiments.o2_m3ed import run
        archive = BASE/'O2_M3ED_20261213'/ds
        cfg = json.loads((archive/'config.json').read_text())
        path = RAW/cfg['pickle']
        assert digest(path)==cfg['sha256']
        data = run.load(RAW,path)
        rows = data['train']
        cfg.update(seed=seed,modalities='TAV' if student else view.upper(),kd_weight=float(student))
        save('config.json',cfg)
        def fit(target):
            curve = []
            def record(model,epoch):
                curve.append(run.score(model,data['test'],'cuda'))
                save('curve.json',curve)
            net = run.fit(data,target,seed,'cuda',cfg['epochs'],job,lr=cfg['lr'],
                          dropout=cfg['dropout'],batch_size=cfg['batch_size'],
                          epoch_hook=record if student else None)
            if student:
                assert len(curve)==cfg['epochs']
                print('peak',max(x['wf1'] for x in curve))
            return net
        if student:
            assert list(bank)==list(rows)
            assert all(torch.equal(bank[k][1],rows[k][-1]) for k in rows)
            fit({k:q[None] for k,(q,y) in bank.items()})
        else:
            create = run.O2
            run.O2 = lambda dsname: mask_net(create(dsname),view)
            if role=='check':
                check(run.O2('m3ed_is10' if ds=='f1' else 'm3ed'),next(run.batches(rows,'cpu'))[1],view)
            else:
                if view=='tv':
                    source = BASE/'O2_M3ED_Audio_20261214'/f'TV{ds[-1]}_42'
                    prior = json.loads((source/'config.json').read_text())
                    assert all(cfg[k]==prior[k] for k in ('modalities','sha256','seed','epochs','lr','selection'))
                    net = run.O2('m3ed_is10' if ds=='f1' else 'm3ed')
                    net.load_state_dict(torch.load(source/'best.pt',map_location='cpu',weights_only=True))
                    ref = json.loads((source/'metrics.json').read_text())
                    assert abs(run.score(net,data['val'],'cpu')['wf1']-max(x['wf1'] for x in ref['val']))<1e-6
                else:
                    source = job
                    net = fit(None)
                special = run.cache([net.cpu()],rows,'cpu')
                assert list(special)==list(rows)
                targets(ds,list(rows),[v[-1] for v in rows.values()],torch.cat(list(special.values()),1)[0],
                        lambda s:archive/f'ce_{s}/best.pt',source/'best.pt')
    else:
        archive = BASE/'O2_KDHigh_20261213'/ds
        sys.path[:0]=[str(archive/'code'),str(archive)]
        import kd
        for name in ('code','base','source_commit.txt'):
            Path(name).symlink_to(archive/name)
        cfg = kd.setup(ds,seed)
        assert cfg['training']['causal'] and not cfg['training']['class_weight']
        if student:
            Path(ds+'.pt').symlink_to(prep/'targets.pt')
            save(ds+'.json',meta)
            kd.ALPHA = 1.
            if seed==0:
                kd.run('check',ds,seed)
            kd.run('train',ds,seed)
            kd.run('verify',ds,seed)
        else:
            tr = kd.train
            build = tr.build_model
            tr.build_model = lambda c:mask_net(build(c),view)
            config = tr.MixerConfig(**cfg['model'])
            if role=='check':
                check(tr.build_model(config),next(iter(kd.loader(cfg,'train'))),view)
            else:
                if view=='tv':
                    source = BASE/'O2_CSSViews_20261215'/f'{ds}_tv_42/fit'
                    assert (source.parent/'verified').exists()
                else:
                    source = job/'fit'
                    args = argparse.Namespace(**cfg['training'])
                    args.output, args.teacher_view = str(source),view
                    tr.run_training(args,config)
                info = kd.read(source/'config.json')
                assert info['training']['teacher_view']==view and info['training']['seed']==42
                assert all(info[k]==cfg[k] for k in ('train_dialogue_ids','test_dialogue_ids','pickle_sha256','model'))
                assert len(kd.read(source/'history.json'))==cfg['training']['epochs']
                net = kd.reload_model(cfg,source/'best_test.pt')
                assert tr.evaluate(net,kd.loader(cfg,'test'),'cpu')==kd.read(source/'best_test_predictions.json')
                keys,labels,ps=[],[],[]
                with torch.no_grad():
                    for b in kd.loader(cfg,'train'):
                        keys.extend(b['dialogue_ids'])
                        labels.extend(y[v] for y,v in zip(b['labels'],b['umask']))
                        ps.append(net(b)['logits'][b['umask']].softmax(-1))
                assert keys==cfg['train_dialogue_ids']
                targets(ds,keys,labels,torch.cat(ps),lambda s:archive/f'base/{ds}_O2_seed{s}/best_test.pt',
                        source/'best_test.pt')
    Path('verified').touch()


if __name__=='__main__':
    main(*sys.argv[1:])
