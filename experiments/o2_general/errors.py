"""Aggregate only the saved validation predictions, at each run's own dev peak."""
import csv,json,sys
from pathlib import Path
import numpy as np
def load(p):
    return json.loads(p.read_text())
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['session','seed','mode','class','support','tp','fp','fn','precision','recall','f1','by_predicted_class'])
for f in range(1,5):
    for seed in (0,1,42):
        for m in load(Path('plan.json')):
            p=Path('runs')/f'{m}-Ses0{f}-iemocap_O2_seed{seed}'
            data=load(p/'best_dev_predictions.json')
            if m=='baseline':
                labels=data['labels']
            assert labels==data['labels']
            cm=np.zeros((6,6),dtype=int)
            np.add.at(cm,(labels,data['predictions']),1)
            for i,name in enumerate(load(p/'config.json')['classes']):
                tp=cm[i,i]
                count=cm[i].sum()
                predicted=cm[:,i].sum()
                f1=200*tp/(count+predicted)
                assert abs(f1-100*data['class_f1'][i])<1e-6
                out.writerow([f,seed,m,name,count,tp,predicted-tp,count-tp,100*tp/max(1,predicted),100*tp/count,f1,cm[i].tolist()])
