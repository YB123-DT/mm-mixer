"""Read frozen Table 4 data setup and scoring without rerunning the other experiments."""
from pathlib import Path
import sys
source=Path(__file__).with_name('score.py').read_text()
prefix,body=source.split("for ds in ['iemocap','f4']:")
exec(prefix)
for ds in sys.argv[1:]:
    import textwrap
    exec(textwrap.dedent(body.split('    for name,m in pool.items():')[0]))
    shared=pairs(pool['cdcp']['42'][1],use)
    assert len(shared[0])==dict(iemocap=7498,f4=70038)[ds]
    q=np.load('../mm_qwen1222/'+ds+'.npz')
    np.testing.assert_array_equal(q['y'],y)
    np.testing.assert_array_equal(q['lengths'],l)
    assert (q['p'][first].argmax(1)==q['s'][first].argmax(1)).all()
    wf=[]
    for key in ('p','s'):
        pred=q[key].argmax(1)
        mat=np.bincount(y*10+pred,minlength=100).reshape(10,10)
        n=mat.sum(1)
        wf.append(round(100*(2*n*mat.diagonal()/np.maximum(1,n+mat.sum(0))).sum()/len(y),4))
        print(ds,key,'WF1',100*(2*n*mat.diagonal()/np.maximum(1,n+mat.sum(0))).sum()/len(y),'counts',mat.sum(0))
    row=measure('Qwen2.5-7B-Instruct',{'zero-shot':(q['p'],q['s'])},shared)
    print(row)
    results.append(row+[wf[1],round(wf[0]-wf[1],4)])
with open(dest/'qwen.csv','w') as f:
    w=csv.writer(f, lineterminator="\n")
    w.writerow('dataset model mode wf1 direct_hit pairs turns bootstrap full single gain reply_wf1 wf1_change'.split())
    w.writerows(results)
