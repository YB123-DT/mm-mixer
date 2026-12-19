import csv,json,statistics
from pathlib import Path
root=Path('results/o2_efficiency')
rows=[]
for key,label in zip('magtkd confilmer dialoguernn mmgcn mmdfn m3net ada2i sdt css cdcp mixer'.split(),['MAGTKD','ConFilMER','DialogueRNN','MMGCN','MM-DFN','M3Net','Ada2I','SDT','CSS','CDCP','MM-Mixer']):
 a,b=[json.loads((root/f'{key}_{m}.json').read_text()) for m in ('count','cpu')]
 for k in ['valid','parameters','batch','source','sha','torch','model']:assert a[k]==b[k]
 assert sum(a['valid'])==1623 and a['batch']==16 and len(b['raw_ms'])==7
 rows.append([label,'%.2f'%(a['parameters']/1e6),'%.2f'%(sum(a['flops'])/1623e6),'%.3f'%(statistics.median(b['raw_ms'])/1623)])
with (root/'summary.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['model','params_m','mflops','ms']);w.writerows(rows)
