"""Audit error correction and retention with the same fixed ensemble as retention.py."""
import csv
from pathlib import Path
import sys
import retention as r

original = r.job
root = Path('../O2_Competition_20261215')


def folder(ds,mode,s):
    if mode=='mean':
        return original(ds,mode,s)
    if mode in ('uniform','errors','boundary'):
        return Path('../O2_HardRival_20261215')/f'{ds}_{mode}_{s}'
    if mode in ('change','release','repeat'):
        return root/f'{ds}_{mode}_{s}'
    return Path(f'{ds}_{mode}_{s}')


if __name__=='__main__':
    r.job = folder
    r.modes = sys.argv[2:]
    with open(sys.argv[1]+'.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('dataset selection mode seed n rival_agreement rank_spearman wf1 acc agree_teacher_correct agree_teacher_wrong acc_teacher_correct acc_teacher_wrong teacher_acc'.split())
        for ds in ('iemocap','f4'):
            r.run(ds,w)
