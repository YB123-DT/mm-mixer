"""M3ED f1. Select by mean validation WF1 over all three seeds."""
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys

from .run import SEEDS

BASE = (6.25e-5, .4, 32)
LR = [BASE]+[(v,.4,32) for v in (1e-5,2e-5,3e-5,5e-5,1e-4,2e-4)]
ROOT = Path('sweep')


def key(c):
    return 'lr%g_d%g_b%d' % c


def folder(c,seed,stage='ce'):
    return (Path('original') if c==BASE else ROOT/key(c))/f'{stage}_{seed}'


def read(path):
    return json.loads(path.read_text())


def train(stage, c, seed):
    from .run import load, fit, cache, O2, score, torch, hashlib
    cfg = read(Path('original/config.json'))
    path = Path('/data2/yb/datasets/M3ED/official') / cfg['pickle']
    data = load(path.parent,path)
    dev = 'cuda:0'
    def restore(s,mode):
        d = folder(c,s,mode)
        model = O2('m3ed_is10').to(dev)
        model.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True),strict=True)
        m = read(d/'metrics.json')
        assert score(model,data['val'],dev)['wf1']==m['val'][m['epoch']-1]['wf1']
        return model.eval()
    if stage=='test':
        assert key(c)==read(ROOT/'selection.json')['winner']
        result = {}
        for mode in ['ce','kd']:
            values = []
            for s in SEEDS:
                d = folder(c,s,mode)
                m = read(d/'metrics.json')
                metrics = score(restore(s,mode),data['test'],dev)
                if 'test' in m:
                    assert metrics==m['test']
                values.append(dict(seed=s,epoch=m['epoch'],sha256=hashlib.sha256((d/'best.pt').read_bytes()).hexdigest(),**metrics))
            result[mode] = values
        (ROOT/'test.json').write_text(json.dumps(result,indent=2)+'\n')
        return
    target = None
    if stage=='kd':
        assert key(c)==read(ROOT/'selection.json')['winner']
        target = cache([restore(s,'ce') for s in SEEDS],data['train'],dev)
        assert sum(p.shape[1] for p in target.values())==17427
    dest = folder(c,seed,stage)
    dest.mkdir(parents=True,exist_ok=False)
    params = dict(lr=c[0],dropout=c[1],batch_size=c[2])
    cfg.update(params,seed=seed,stage=stage,gpu=os.environ['CUDA_VISIBLE_DEVICES'],torch=torch.__version__)
    (dest/'config.json').write_text(json.dumps(cfg,indent=2))
    fit(data,target,seed,dev,50,dest,evaluate_test=False,**params)


def ranking(configs):
    rows = []
    for c in configs:
        vals = []
        for s in SEEDS:
            m = read(folder(c,s)/'metrics.json')
            assert m['seed']==s and len(m['val'])==50
            peak = max(v['wf1'] for v in m['val'])
            assert peak==m['val'][m['epoch']-1]['wf1']
            vals.append(peak)
        rows.append(dict(config=c,name=key(c),validation=vals,mean=mean(vals),sd=stdev(vals)))
    return sorted(rows,key=lambda r:-r['mean'])


def launch():
    from concurrent.futures import ThreadPoolExecutor
    from subprocess import check_output,run
    import time
    ROOT.mkdir(exist_ok=True)
    def worker(gpu,jobs):
        for stage,c,s in jobs:
            if stage!='test' and (folder(c,s,stage)/'metrics.json').exists():
                continue
            while True:
                uuid,free,util=check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
                if int(free)>3200:
                    break
                time.sleep(30)
            print(time.time(),gpu,uuid,free,util,stage,key(c),s,flush=True)
            log = ROOT/f'{stage}_{key(c)}_{s}.log'
            with log.open('w') as f:
                run([sys.executable,'-u','-m','experiments.o2_m3ed.tune',stage,*map(str,c),str(s)],
                    check=True,stdout=f,stderr=f,env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid))
    def sweep(jobs):
        with ThreadPoolExecutor(8) as pool:
            tasks=[]
            for j,g in enumerate([2,3,0,1,2,3,0,1]):
                if jobs[j::8]:
                    tasks.append(pool.submit(worker,g,jobs[j::8]))
                    time.sleep(1)
            for task in tasks:
                task.result()
    sweep([('ce',c,s) for s in SEEDS for c in LR[1:]])
    lr = ranking(LR)[0]['config'][0]
    print('lr selected',lr,flush=True)
    configs = LR+[(lr,d,b) for d,b in [(.2,32),(.3,32),(.5,32),(.4,16),(.4,64)]]
    sweep([('ce',c,s) for s in SEEDS for c in configs[len(LR):]])
    rows = ranking(configs)
    best = rows[0]['config']
    (ROOT/'selection.json').write_text(json.dumps(dict(winner=key(best),ranking=rows),indent=2)+'\n')
    print('selected',best,flush=True)
    sweep([('kd',best,s) for s in SEEDS])
    worker(2,[('test',best,0)])
    print('verified',flush=True)


if __name__=='__main__':
    if len(sys.argv)==1:
        launch()
    else:
        train(sys.argv[1],(float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])),int(sys.argv[5]))
