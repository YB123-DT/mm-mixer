import csv
import json
from pathlib import Path
from statistics import mean, stdev


def read(p):
    return json.loads(p.read_text())


with open('fixed.csv','w') as f:
    writer = csv.writer(f,lineterminator='\n')
    writer.writerow(['dataset','method','seed','epoch','wf1','acc','delta_vs_mean'])
    for mode in ('E4','E5'):
        scores = []
        for seed in (0,1,42):
            job = Path(f'iemocap_{mode}_{seed}')
            assert (job/'verified').exists()
            suffix = Path('runs',f'iemocap_O2_seed{seed}')
            d = job/suffix
            ref = Path('../O2_KDHigh_20261213/iemocap/T1_A1')/suffix
            cfg, base = [read(p/'config.json') for p in (d,ref)]
            for key in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256','parameter_count'):
                assert cfg[key] == base[key]
            args = cfg['training']
            for key in ('lr','lr_scheduler','seed','weight_decay','batch_size','epochs','kd_alpha'):
                assert args[key] == base['training'][key]
            meta = args['kd_meta']
            assert meta['method']==mode and meta['source_cache']==base['training']['kd_meta']['cache']
            hist = read(d/'history.json')
            assert len(hist)==100
            best = max(hist,key=lambda x:x['weighted_f1'])
            assert best['epoch']==read(d/'best_test_metrics.json')['epoch']
            score = best['weighted_f1']*100
            scores.append(score)
            delta = score-100*max(r['weighted_f1'] for r in read(ref/'history.json'))
            writer.writerow(['iemocap',mode,seed,best['epoch'],score,best['accuracy']*100,delta])
        print(mode,scores,mean(scores),stdev(scores))
