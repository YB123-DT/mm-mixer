"""Verify conditional accuracy and publish the implied change in counts vs teachers."""
import csv
from pathlib import Path
from statistics import mean, stdev

out = Path('results/o2_e')


def rows(name):
    with (out/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def summarize():
    seen = {}
    for name in ('competition','hard','replace','views','joint'):
        for r in rows(name):
            key = r['dataset'],r['mode'],int(r['seed'])
            assert key not in seen or seen[key]==r
            seen[key] = r
    assert len(seen)==13*6
    replays = [r for r in rows('retention') if r['mode']=='mean']
    for name in ('competition','hard','replace','joint'):
        replays.extend(rows(name+'_replay'))
    replay = {(r['dataset'],r['mode'],int(r['seed']),r['selection']):r for r in replays}
    assert len(replay)==len(replays)==10*9
    for ds,selection in [('iemocap','peak'),('f4','peak'),('f4','val')]:
        for mode in dict.fromkeys(k[1] for k in seen):
            scores,diagnostics = [],[]
            for seed in (0,1,42):
                key = ds,mode,seed
                s = float(seen[key]['peak_wf1' if selection=='peak' else 'val_selected_wf1'])
                scores.append(s)
                if mode in ('pairmean','mixture','twice'):
                    continue
                r = replay[(*key,selection)]
                assert abs(float(r['wf1'])-s)<1e-6
                n = int(r['n'])
                correct = round(n*float(r['teacher_acc'])/100)
                kept = round(correct*float(r['acc_teacher_correct'])/100)
                saved = round((n-correct)*float(r['acc_teacher_wrong'])/100)
                assert abs(100*(kept+saved)/n-float(r['acc']))<1e-6
                diagnostics.append([float(r['acc_teacher_correct']),float(r['acc_teacher_wrong']),saved,correct-kept])
            if mode=='mean':
                ref = scores
            vals = [mean(scores),stdev(scores),mean(scores)-mean(ref),sum(a>b for a,b in zip(scores,ref))]
            vals.extend([mean(v) for v in zip(*diagnostics)] if diagnostics else ['']*4)
            yield [ds,selection,mode,*[round(v,4) if v!='' else '' for v in vals]]


if __name__=='__main__':
    records = list(summarize())
    with (out/'correction_summary.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('dataset selection mode wf1 sd delta_vs_KD wins retain_pct correct_pct saved lost'.split())
        writer.writerows(records)
