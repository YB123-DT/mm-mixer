"""Run from repo root. Reuse upstream parsing and Table 4 evaluation."""
import ast,sys,textwrap,csv
import numpy as np
from pathlib import Path
dest=Path(__file__).parent
root=Path('../mm_decode1222')
tree=ast.parse(Path('../mm_instruct1222/code/main_new.py').read_text())
for fn in tree.body:
    if isinstance(fn,ast.FunctionDef) and fn.name in ('match_text','edit_distance','optimize_output'):
        exec(ast.unparse(fn))
def wf1(y,p):
    return sum(200*(y==c).sum()*((p==c)&(y==c)).sum()/((y==c).sum()+(p==c).sum()) for c in set(y))/len(y)
rows=[]
for ds in ('iemocap','f4'):
    names=('happy sad neutral angry excited frustrated' if ds=='iemocap' else 'happy neutral sad disgust anger fear surprise').split()
    baseline=np.load('../mm_names1222/qwen/'+ds+'.npz')
    y=baseline['y']
    for k in ['official','direct','label']:
        file=root/k/(ds+'.npz')
        if not file.exists():continue
        z=np.load(file)
        np.testing.assert_array_equal(y,z['y'])
        np.testing.assert_array_equal(baseline['lengths'],z['lengths'])
        for mode,out in enumerate(z['out']):
            view=['full','reply'][mode]
            if k=='label':
                for method,a in zip(['G0','G2','G3'],out.transpose(1,0,2)):
                    assert np.isfinite(a).all()
                    pred=a.argmax(-1)
                    if method=='G0':print(ds,view,'G0 concordance',np.mean(pred==baseline[['p','s'][mode]].argmax(1)))
                    rows.append([ds,method,view,round(wf1(y,pred),3),len(y),'','','',''])
            else:
                words=[s.strip() for s in out]
                hits=[match_text(s,names) for s in words]
                pred=np.array([names.index(m[0] if m else optimize_output(s,names)) for m,s in zip(hits,words)])
                strict=np.array([names.index(s.lower()) if s.lower() in names else -1 for s in words])
                rows.append([ds,'InstructERC-template' if k=='official' else 'G1',view,round(wf1(y,pred),3),len(y),sum(s in names for s in words),sum(not m for m in hits),sum(len(m)>1 for m in hits),round(wf1(y,strict),3)])
with open(dest/'decode.csv','w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('dataset method view WF1 N exact_lowercase edit_fallback multiple_matches strict_casefold_WF1'.split())
    writer.writerows(rows)
