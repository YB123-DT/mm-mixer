"""Replay a random five-turn history or transplant exactly the same histories across dialogues."""
import sys
from pathlib import Path
import numpy as np

seed=int(sys.argv[1])
ds='iemocap'
code=Path('decode.py').read_text()
exec(code[:code.index('for ds in')])
exec('if True:\n'+src[src.index('        labels='):src.index('        chosen=')])
cache=np.load('retrieved.npz')
np.testing.assert_array_equal(cache['y'],y)
doc=np.repeat(np.arange(len(lengths)),lengths)
rng=np.random.default_rng(seed)
index=np.full((2,len(y),5),-1)
for start,n in zip(np.cumsum([0]+lengths),lengths):
    for i in range(start,start+n):
        s=np.sort(rng.choice(np.arange(start,i),min(5,i-start),replace=False))
        if i-start>5:index[0,i]=s
active=np.flatnonzero(index[0,:,0]>=0)
if seed==42:np.testing.assert_array_equal(index[0,active],cache['index'][1,active])
# Preserve target speaker and the marginal distribution of five-turn histories.
for speaker in sorted(set(data[i][0] for i in active)):
    ix=np.array([i for i in active if data[i][0]==speaker])
    order=rng.permutation(len(lengths))
    ids_sorted=ix[np.argsort(order[doc[ix]],kind='stable')]
    gap=np.bincount(doc[ix]).max()
    donor=np.roll(ids_sorted,rng.integers(gap,len(ix)-gap+1))
    index[1,ids_sorted]=index[0,donor]
assert (doc[index[1,active]]!=doc[active,None]).all()
assert (index[0,active]<active[:,None]).all()
out=np.tile(cache['out'][0],(2,1,1))
if seed==42:out[0]=cache['out'][1]
tasks={}
for i in active:
    for m in range(int(seed==42),2):
        s=index[m,i]
        lines=['Speaker '+sp+': '+txt for sp,txt in [data[j] for j in [*s,i]]]
        msg='Identify the emotion of the speaker in the last utterance. Use only the dialogue shown. Choose exactly one emotion.\n'+', '.join(names)+'\n'+'\n'.join(lines)+'\nAnswer with the lowercase emotion name only.'
        q=tok.apply_chat_template([dict(role='user',content=msg)],add_generation_prompt=True,tokenize=True,date_string='22 Dec 2026')
        tasks.setdefault(tuple(q),[]).append((m,i))
tasks=sorted(tasks.items(),key=lambda t:len(t[0]))
print(ds,len(tasks))
k=0
while k<len(tasks):
    end=k+1
    while end<len(tasks) and (end-k+1)*(len(tasks[end][0])+12)<=4096:end+=1
    vals=score([list(t[0]) for t in tasks[k:end]],k==0)[:,1]
    for (_,pairs),v in zip(tasks[k:end],vals):
        for m,i in pairs:
            out[m,i]=v
    if end//1500>k//1500 or end==len(tasks):print(end,len(tasks))
    k=end
assert np.isfinite(out).all()
np.savez('null.npz',out=out,index=index,y=y)
