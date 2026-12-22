"""Run from repo root. Table 4, original fixed pairs and human support."""
from pathlib import Path
import textwrap
src=Path(__file__).with_name('score.py').read_text()
prefix,body=src.split("for ds in ['iemocap','f4']:")
exec(prefix)
for ds in ('iemocap','f4'):
    exec(textwrap.dedent(body.split('    for name,m in pool.items():')[0]))
    shared=pairs(pool['cdcp']['42'][1],use)
    z=np.load('../mm_decode1222/label/'+ds+'.npz')
    np.testing.assert_array_equal(z['y'],y)
    for k,method in enumerate(['G0','G2','G3']):
        f,s=z['out'][:,:,k]
        results.append(measure(method,{'Qwen2.5-7B':(f,s)},shared))
    for mode in (0,1):
        a,b=z['out'][mode,:,1:].transpose(1,0,2)
        print(ds,mode,'G2/G3 different primary and rival counts',(a.argmax(1)!=b.argmax(1)).sum(),(rival(a)!=rival(b)).sum())
with open(dest/'decode_pair.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('dataset method model wf1 direct_hit pairs turns bootstrap full single gain'.split())
    w.writerows(results)
