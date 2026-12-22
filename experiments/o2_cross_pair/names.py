"""Score all verbalizers with a shared prefix and isolated causal branches."""
import json,sys,time
import numpy as np
import torch,transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
which=sys.argv[1]
path={'yi':'./model','llama':'../../PairLlama1222/model','qwen':'/data2/yb/models/Qwen2.5-7B-Instruct'}[which]
torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained(path,use_fast=which!='yi')
model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
print(torch.__version__,transformers.__version__,path,torch.cuda.get_device_name())
@torch.inference_mode()
def score(batch,check):
    n=max(map(len,batch))
    b=len(batch)
    tail=[v for seq in ids for v in seq[:-1]]
    size=n+len(tail)
    x=torch.tensor([[tok.eos_token_id]*(n-len(q))+q+tail for q in batch],device='cuda')
    pos=torch.arange(size,device='cuda')
    mask=pos[:,None]>=pos
    pred=[];targets=[];start=n
    for seq in ids:
        end=start+len(seq)-1
        mask[start:end,n:start]=False
        pos[start:end]=torch.arange(n,n+len(seq)-1,device='cuda')
        pred.extend([n-1]+list(range(start,end)))
        targets+=seq
        start=end
    pad=torch.tensor([n-len(q) for q in batch],device='cuda')
    ok=mask[None] & (torch.arange(size,device='cuda')>=pad[:,None])[:,None,:]
    attn=torch.zeros_like(ok,dtype=torch.float16).masked_fill_(~ok,torch.finfo(torch.float16).min)
    p=(pos[None]-pad[:,None]).clamp_min(0)
    h=model.model(input_ids=x,position_ids=p,attention_mask=attn[:,None],use_cache=False).last_hidden_state
    lp=model.lm_head(h[:,pred]).float().log_softmax(-1)[:,range(len(pred)),targets]
    z=torch.stack([v.mean(1) for v in lp.split(list(map(len,ids)),dim=1)],1)
    if check:
        for j,seq in enumerate(ids):
            q=batch[0]+seq[:-1]
            a=model.model(input_ids=torch.tensor([q],device='cuda'),use_cache=False).last_hidden_state
            ref=model.lm_head(a[0,-len(seq):]).float().log_softmax(-1)[range(len(seq)),seq].mean()
            assert abs(ref-z[0,j])<0.12,(j,ref,z[0,j])
        print('verified independent label scores')
    return z.softmax(1).cpu().numpy()
for pilot in (True,False):
    if not pilot:
        from pathlib import Path
        while not Path('go').exists():time.sleep(3)
    for ds in ('f4','iemocap'):
        labels=('Happy Neutral Sad Disgust Anger Fear Surprise' if ds=='f4' else 'Happy Sad Neutral Angry Excited Frustrated').split()
        data,lengths,y=json.load(open(ds+'.json'))
        if ds=='f4':
            ann=json.load(open('/data2/yb/datasets/M3ED/official/annotation.json'))
            turns=[t for k in data for t in ann[k.rsplit('_',1)[0]][k]['Dialog'].values()]
            assert [labels.index(t['EmoAnnotation']['final_main_emo']) for t in turns]==y
            data=[[t['Speaker'],t['Text']] for t in turns]
        names=[x.lower() for x in labels]
        ids=[tok.encode(x,add_special_tokens=False) for x in names]
        chosen=np.random.default_rng(42).choice(len(y),128,replace=False) if pilot else np.arange(len(y))
        tasks=[]
        for j,i in enumerate(chosen):
            start=sum(lengths[:np.searchsorted(np.cumsum(lengths),i,side='right')])
            for mode in range(3 if pilot else 2):
                shift=mode if pilot else 0
                lines=['Speaker '+sp+': '+txt for sp,txt in data[start if pilot or not mode else i:i+1]]
                msg='Identify the emotion of the speaker in the last utterance. Use only the dialogue shown. Choose exactly one emotion.\n'+', '.join(names[shift:]+names[:shift])+'\n'+'\n'.join(lines)+'\nAnswer with the lowercase emotion name only.'
                q=tok.apply_chat_template([dict(role='user',content=msg)],add_generation_prompt=True,tokenize=True,date_string='22 Dec 2026')
                tasks.append((len(q),j,mode,q))
        tasks.sort()
        out=np.zeros((3 if pilot else 2,len(chosen),len(ids)))
        k=0
        while k<len(tasks):
            end=k+1
            while end<len(tasks) and (end-k+1)*(tasks[end][0]+12)<=4096:end+=1
            batch=tasks[k:end]
            out[[t[2] for t in batch],[t[1] for t in batch]]=score([t[-1] for t in batch],pilot and k==0)
            if k//1000!=end//1000:print(ds,end,len(tasks),torch.cuda.max_memory_allocated()/1e9)
            k=end
        assert np.allclose(out.sum(-1),1)
        a=out.argmax(2)
        print(ds,'counts',[np.bincount(v,minlength=len(ids)).tolist() for v in a])
        if pilot:
            print('stable',(a==a[0]).all(0).sum(),'same position',((a-np.arange(3)[:,None])%len(ids)==a[0]).all(0).sum())
            np.savez(ds+'_pilot.npz',out=out,chosen=chosen)
        else:
            first=np.cumsum([0]+lengths[:-1])
            print('first',abs(out[0,first]-out[1,first]).max())
            np.savez(ds+'.npz',p=out[0],s=out[1],y=y,lengths=lengths)
