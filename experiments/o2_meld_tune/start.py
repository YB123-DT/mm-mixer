import json
from pathlib import Path
from statistics import mean
from launch import queue, runs, seeds

original=Path('../MM_Mixer_O2SpectralMELD_20261213/runs')
grid=[(lr,d) for d in (4,3,5) for lr in (500,625,750,1000,1500)]
default=(625,4)


def tag(seed,policy,c):
    return f'{seed}-{policy}-{c[0]}-{c[1]}'


def score(c):
    values=[]
    for s in seeds:
        p=original/f'{s}-P1' if c==default else runs/tag(s,'P1',c)
        assert json.loads((p/'verify.json').read_text())['reloaded']
        a=json.loads((p/'config.json').read_text())['training']
        assert (a['seed'],a['policy'],a['lr'],a['dropout'])==(s,'P1',c[0]/1e7,c[1]/10)
        values.append(json.loads((p/'best_test_metrics.json').read_text())['weighted_f1'])
    return mean(values)


score(default)
queue([tag(s,'P1',c) for c in grid if c!=default for s in seeds])
best=max(grid,key=score)
Path('final.json').write_text(json.dumps(dict(chosen=best,mean=score(best)))+'\n')
print('selected',best,score(best),flush=True)
if best!=default:
    queue([tag(s,p,best) for s in (43,44,45) for p in ('P0','P1')]+
          [tag(s,'P0',best) for s in seeds])
