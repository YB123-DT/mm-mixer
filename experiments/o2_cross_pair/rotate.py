from pathlib import Path
s=Path('qinfer.py').read_text()
s=s.replace('    tasks.sort()', '''    # Three versions of identical full-history inputs on uniformly sampled turns.
    pool=[t for t in tasks if t[2]==0]
    chosen=np.random.default_rng(42).choice(len(pool),128,replace=False)
    tasks=[]
    for pos,idx in enumerate(chosen):
        _,i,_,_=pool[idx]
        start=np.searchsorted(np.cumsum(lengths),i,side='right')
        lines=['Speaker '+sp+': '+txt for sp,txt in data[sum(lengths[:start]):i+1]]
        for shift in range(3):
            opts=' '.join(c+'='+name for c,name in zip(letters,labels[shift:]+labels[:shift]))
'''+s[s.index('                msg='):s.index('    tasks.sort()')].replace('                ','            ').replace('len(seq),i,mode','len(seq),pos,shift')+'''    tasks.sort()''')
s=s.replace('(2,len(y),','(3,128,').split('    first=np.cumsum')[0]+'''
    for shift,row in enumerate(out):
        pred=row.argmax(1)
        print(ds,shift,'D label',labels[(3+shift)%len(labels)],'letter counts',np.bincount(pred,minlength=len(labels)))
    np.savez(ds+'_rot.npz',out=out,chosen=chosen)
'''
Path('rotate_infer.py').write_text(s)
