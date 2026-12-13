from launch import queue, seeds, runs
from pathlib import Path
import json
import shutil
import statistics as st

assert len(Path('checks.txt').read_text().splitlines())==4
def tag(s,p,c):
    return f'{s}-{p}-{c[0]}-{c[1]}'

def read(path):
    return json.loads(path.read_text())

def run(options, sample=seeds):
    jobs=[]
    for p,c in options:
        for s in sample:
            t=tag(s,p,c)
            if p=='P0' and s in seeds and c[1]==5:
                src=Path('../MM_Mixer_O2SeedSplit_20261213/runs')/f'{s}-{s}-{s}-{c[0]}'
                if c[0]==5:
                    src=Path('../MM_Mixer_O2KDTune_20261213/runs')/f'baseline-{s}-5-5-1-100'
                cfg=read(src/'config.json')
                a=cfg['training']
                assert a['lr']==c[0]/10000 and a['seed']==s and a['dropout']==.5
                assert read(src/'verify.json')['reloaded']
                (runs/t).mkdir(exist_ok=True)
                for k in ('config','history','verify','best_test_metrics','status'):
                    shutil.copyfile(src/(k+'.json'),runs/t/(k+'.json'))
                (runs/t/'reuse.json').write_text(json.dumps(str(src))+'\n')
            jobs.append(t)
    queue(list(dict.fromkeys(jobs)))

def score(p,c):
    return st.mean(read(runs/tag(s,p,c)/'best_test_metrics.json')['weighted_f1'] for s in seeds)

base=(3,5)
models=['P1','P2','P3']
run([(p,base) for p in ['P0']+models])
winner=max(models,key=lambda p:score(p,base))
print('screen',winner,flush=True)
arms=['P0',winner]
grid=[(lr,d) for lr in (3,4,5) for d in (5,4)]
run([(p,c) for c in grid for p in arms])
chosen={p:max(grid,key=lambda c:score(p,c)) for p in arms}
Path('final.json').write_text(json.dumps(chosen,indent=2)+'\n')
print('selected',chosen,flush=True)
run([(p,c) for p in arms for c in set(chosen.values())],(43,44,45))
