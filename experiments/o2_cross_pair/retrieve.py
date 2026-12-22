"""Use frozen Qwen text features and reply-only G2 predictions for causal retrieval."""
import sys,json,torch,numpy as np
from pathlib import Path
ds=sys.argv[1]
code=Path('decode.py').read_text()
exec(code[:code.index('for ds in')])
exec('if True:\n'+src[src.index('        labels='):src.index('        chosen=')])
base=np.load(ds+'.npz')
assert np.array_equal(base['y'],y) and np.array_equal(base['lengths'],lengths)
full,single=base['out'][:,:,1]
def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
emotion=unit(torch.tensor(single).softmax(1).numpy())
tok.padding_side='right'
vec=[]
with torch.inference_mode():
    for k in range(0,len(data),32):
        x=tok([t or ' ' for _,t in data[k:k+32]],padding=True,return_tensors='pt').to('cuda')
        h=model.model(**x,use_cache=False).last_hidden_state.float()
        vec.append((h*x.attention_mask[:,:,None]).sum(1).cpu().numpy())
semantic=unit(np.concatenate(vec))
rng=np.random.default_rng(42)
choices=['recent','random','semantic','emotion']
out=np.tile(full,(4,1,1))
index=np.full((4,len(y),5),-1)
tasks={}
tokens=np.zeros((4,len(y)),int)
for start,n in zip(np.cumsum([0]+lengths),lengths):
    for i in range(start,start+n):
        past=np.arange(start,i)
        def top(x):
            return np.sort(past[np.argsort(x[past]@x[i],kind='stable')[-5:]])
        sets=[past[-5:],np.sort(rng.choice(past,min(5,len(past)),replace=False)),top(semantic),top(emotion)]
        for m,s in enumerate(sets):
            assert len(s)==min(5,i-start) and (s<i).all() and (s>=start).all() and (np.diff(s)>0).all()
            index[m,i,:len(s)]=s
            lines=['Speaker '+sp+': '+txt for sp,txt in [data[j] for j in [*s,i]]]
            msg='Identify the emotion of the speaker in the last utterance. Use only the dialogue shown. Choose exactly one emotion.\n'+', '.join(names)+'\n'+'\n'.join(lines)+'\nAnswer with the lowercase emotion name only.'
            q=tok.apply_chat_template([dict(role='user',content=msg)],add_generation_prompt=True,tokenize=True,date_string='22 Dec 2026')
            tokens[m,i]=len(q)
            if len(past)>5 or i==5:tasks.setdefault(tuple(q),[]).append((m,i))
tasks=sorted(tasks.items(),key=lambda t:len(t[0]))
print(ds,len(tasks))
k=0
while k<len(tasks):
    end=k+1
    while end<len(tasks) and (end-k+1)*(len(tasks[end][0])+12)<=4096:end+=1
    vals=score([list(t[0]) for t in tasks[k:end]],k==0)[:,1]
    for (_,pairs),v in zip(tasks[k:end],vals):
        for m,i in pairs:
            if i==5:assert v.argmax()==full[i].argmax()
            else:out[m,i]=v
    if end//1500>k//1500 or end==len(tasks):print(end,len(tasks))
    k=end
assert np.isfinite(out).all()
np.savez('retrieved.npz',out=out,index=index,tokens=tokens,choices=choices,y=y)
