"""Run on biggpu with audit/project and step experiment roots as arguments."""
import csv
import json
import sys
from pathlib import Path

root,second=map(Path,sys.argv[1:])
def read(mode):
    p=(second if mode=='step' else root)/'runs'/f'{mode}-{ds}_O2_seed{seed}'
    def load(name):
        return json.loads((p/(name+'.json')).read_text())
    assert load('verify')['reloaded']
    metrics=load('best_test_metrics')
    preds=load('best_test_predictions')
    cfg=load('config')
    assert metrics['weighted_f1']==preds['weighted_f1']
    assert len(preds['predictions'])==len(preds['labels'])
    return cfg['test_dialogue_ids'],preds['labels'],preds['predictions'],metrics['epoch']

writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['dataset','mode','seed','base_epoch','epoch','total','changed','fixed','broken','wrong_to_wrong'])
for ds in ('iemocap','meld'):
    for mode in ('project','step'):
        for seed in (0,1,42):
            ids,y,base,e=read('audit')
            other,labels,pred,ep=read(mode)
            assert ids==other and labels==y
            changes=[(a==c,b==c) for a,b,c in zip(base,pred,y) if a!=b]
            writer.writerow([ds,mode,seed,e,ep,len(y),len(changes),changes.count((False,True)),
                             changes.count((True,False)),changes.count((False,False))])
