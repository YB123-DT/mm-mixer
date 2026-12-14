"""Measure teacher-ensemble and student WF1 sensitivity to dialogue-wide modality deletion."""
from .axis_time import DS, IEM, BASE, SEEDS, PCT, inputs, kd, model, batches, forward
from sklearn.metrics import f1_score
import torch
from pathlib import Path
import json


def score(y, p):
    full, tv, av, ta = [100*f1_score(y,v.argmax(-1),average='weighted') for v in p]
    return dict(full=full,tv=tv,drop=full-tv,av=av,ta=ta,drop_t=full-av,drop_v=full-ta)


@torch.inference_mode()
def replay(split):
    rows=inputs(split)
    y=torch.cat([r[-1] for r in rows.values()])
    original=kd.read(Path('../O2_KDAsync_20261214')/f'{DS}_{split}.json')
    ref=kd.read(BASE/('results.json' if IEM else DS+'_results.json'))
    assert len(y)==original['n']
    data=list(batches(rows,'cuda'))
    result={}
    for j,pct in enumerate(PCT):
        e=pct if IEM else pct//2
        cache=BASE/(f'kd{e}.pt' if IEM else f'{DS}_{e}.pt')
        cache_hash=kd.digest(cache)
        out={}
        for role in ('teacher','student'):
            probs=[]
            records=[]
            for i,s in enumerate(SEEDS):
                if IEM:
                    net=kd.train.build_model(kd.train.MixerConfig(**kd.setup(DS,s)['model']))
                    path=(BASE/f'teacher_{s}'/('final.pt' if e==100 else f'epoch{e}.pt')
                          if role=='teacher' else BASE/f'kd{e}_{s}/final.pt')
                else:
                    net=model(DS)
                    path=BASE/(f'{DS}_0_{s}/{e}.pt' if role=='teacher' else f'{DS}_{e}_{s}/50.pt')
                if role=='student':
                    cfg=kd.read(path.parent/'config.json')
                    assert cfg['seed']==s and cfg['targets' if IEM else 'target_hash']==cache_hash
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                net.cuda().eval()
                predictions=[]
                for remove in ('','a','t','v'):
                    chunks=[]
                    for _,b in data:
                        x=dict(b,**{remove:torch.zeros_like(b[remove])}) if remove else b
                        chunks.append(forward(net,x)[b['umask']].softmax(-1))
                    predictions.append(torch.cat(chunks).cpu())
                p=torch.stack(predictions)
                assert torch.isfinite(p).all()
                r=dict(seed=s,sha256=kd.digest(path),**score(y,p))
                if role=='teacher':
                    old=original['runs'][i][j]
                    assert old['sha256']==r['sha256']
                    for a,k in zip(old['drop'],('drop_t','drop','drop_v')):
                        assert abs(a-r[k])<1e-6
                elif split=='test':
                    assert abs(ref['evaluation'][f'kd{e}']['runs'][i]['weighted_f1']*100-r['full'])<1e-6
                probs.append(p)
                records.append(r)
            out[role]=records
            if role=='teacher':
                avg=torch.stack(probs).mean(0)
                out['ensemble']=score(y,avg)
                if split=='train':
                    bank=torch.load(cache,map_location='cpu',weights_only=True)
                    assert list(rows)==list(bank)
                    torch.testing.assert_close(avg[0],torch.cat([bank[k][0] for k in rows]),rtol=2e-4,atol=3e-5)
        result[pct]=out
        print(DS,split,pct,flush=True)
    return result


if __name__=='__main__':
    output={split:replay(split) for split in ('test','train')}
    Path(f'{DS}.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
