"""Print only aggregate metrics and verify all planned runs when complete."""
import json
from pathlib import Path
from statistics import mean, stdev


def read(p):
    return json.loads(p.read_text())


def pack(scores):
    vals = [v['wf1'] for v in scores]
    return dict(mean=mean(vals),sample_sd=stdev(vals) if len(vals)>1 else None,runs=scores)


def o2(root,s):
    d = root/'runs'/f'meld_O2_seed{s}'
    if root.name=='base':
        d = root/d.name
    elif root.name!='T1_A1':
        assert (root/f'verified{s}').exists()
    best = read(d/'best_test_metrics.json')
    assert best['weighted_f1']==max(x['weighted_f1'] for x in read(d/'history.json'))
    return dict(seed=s,epoch=best['epoch'],wf1=100*best['weighted_f1'],
                acc=100*best['accuracy'],f1=[100*v for v in best['class_f1']])


def collect():
    results = {}
    seeds = [0,1,42]
    for name,root in [('O2','base'),('three_O2','../O2_KDHigh_20261213/meld/T1_A1'),
                      ('self_O2','s{}'),('A','A'),('B','B'),('C','C')]:
        results[name] = pack([o2(Path(root.format(s)),s) for s in seeds])
    for name in ['css','sdt','cdcp']:
        d = Path(name)
        meta = read(d/'verified.json')
        teacher = read(d/'meld.json')
        assert len(read(d/'history.json'))==meta['epochs']
        assert meta['peak']==max(read(d/'history.json'),key=lambda r:r['wf1'])
        results[name] = dict(teacher=teacher,student=meta,delta=meta['peak']['wf1']-teacher['wf1'])
    return results


if __name__=='__main__':
    print(json.dumps(collect(),indent=2))
