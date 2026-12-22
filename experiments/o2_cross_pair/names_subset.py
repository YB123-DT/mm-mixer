"""WF1 on unique matched turns with paired dialogue resampling."""
from pathlib import Path
import sys,textwrap
src=Path(__file__).with_name('score.py').read_text()
prefix,body=src.split("for ds in ['iemocap','f4']:")
exec(prefix)
with open(dest/'names_subset.csv','w') as stream:
    writer=csv.writer(stream, lineterminator="\n")
    writer.writerow('dataset model subset n full single gain lower upper'.split())
    for ds in ('iemocap','f4'):
        exec(textwrap.dedent(body.split('    for name,m in pool.items():')[0]))
        ix=np.unique(pairs(pool['cdcp']['42'][1],use)[0])
        for modelname in sys.argv[1:]:
            q=np.load('../mm_names1222/'+modelname+'/'+ds+'.npz')
            for tag,ind in [('all',np.arange(len(y))),('matched',ix)]:
                def wf(pred):
                    c=mask.shape[1]
                    bins=doc[ind]*c*c+y[ind]*c+pred[ind]
                    mat=np.bincount(bins,minlength=D*c*c).reshape(D,-1)
                    cm=(np.vstack([np.ones(D),W])@mat).reshape(-1,c,c)
                    n=cm.sum(2)
                    return 100*(2*n*cm.diagonal(axis1=1,axis2=2)/np.maximum(1,n+cm.sum(1))).sum(1)/n.sum(1)
                f,s=[wf(q[k].argmax(1)) for k in ('p','s')]
                writer.writerow([ds,modelname,tag,len(ind),*np.round([f[0],s[0],f[0]-s[0],*np.percentile((f-s)[1:],[2.5,97.5])],3)])
