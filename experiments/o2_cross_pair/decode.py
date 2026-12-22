"""Run alongside names.py. Qwen2.5 text only, frozen inputs."""
import sys, json, numpy as np, torch
from pathlib import Path
kind=sys.argv.pop(1)
sys.argv.insert(1,'qwen')
src=Path('names.py').read_text()
exec(src.split('for pilot in')[0].replace('return z.softmax(1).cpu().numpy()', '''assert len(set(v[0] for v in ids))==len(ids)
    first_lp=lp[:,np.cumsum([0]+list(map(len,ids[:-1])))]
    return torch.stack([z,z*torch.tensor(list(map(len,ids)),device='cuda'),first_lp],1).cpu().numpy()'''))
tok.padding_side='left'
for ds in (['iemocap'] if kind=='official' else ['f4','iemocap']):
    exec('if True:\n'+src[src.index('        labels='):src.index('        chosen=')])
    tasks=[]
    for start,n in zip(np.cumsum([0]+lengths),lengths):
        for i in range(start,start+n):
            for mode in range(1 if kind=='official' else 2):
                if kind=='official':
                    turns=['\t Speaker_'+str(int(sp!='M'))+':"'+txt+'"' for sp,txt in data[max(start,i-12):i+1]]
                    msg="Now you are expert of sentiment and emotional analysis. The following conversation noted between '### ###' involves several speakers. ### "+''.join(turns)+' ### Please select the emotional label of <'+turns[-1].split('\t')[-1]+'> from <'+', '.join(names)+'>:'
                else:
                    lines=['Speaker '+sp+': '+txt for sp,txt in data[start if not mode else i:i+1]]
                    msg='Identify the emotion of the speaker in the last utterance. Use only the dialogue shown. Choose exactly one emotion.\n'+', '.join(names)+'\n'+'\n'.join(lines)+'\nAnswer with the lowercase emotion name only.'
                q=tok.apply_chat_template([dict(role='user',content=msg)],add_generation_prompt=True,tokenize=True,date_string='22 Dec 2026')
                tasks.append((len(q),i,mode,q))
    tasks.sort()
    print(kind,ds,len(tasks),tasks[-1][0],ids)
    out=np.zeros((2,len(y),3,len(ids))) if kind=='label' else np.full((1 if kind=='official' else 2,len(y)),'',dtype='<U10000')
    k=0
    while k<len(tasks):
        end=k+1
        while end<len(tasks) and (end-k+1)*(tasks[end][0]+12)<=4096 and (kind=='label' or end-k<(8 if kind=='official' else 16)):end+=1
        batch=tasks[k:end]
        qs=[t[-1] for t in batch]
        if kind=='label':
            vals=score(qs,k==0)
        else:
            x=tok.pad({'input_ids':qs},return_tensors='pt').to('cuda')
            with torch.inference_mode():
                ans=model.generate(**x,do_sample=False,num_beams=1,**({'max_length':1200} if kind=='official' else {'max_new_tokens':16}),pad_token_id=tok.pad_token_id,temperature=None,top_p=None,top_k=None)
            vals=tok.batch_decode(ans[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        out[[t[2] for t in batch],[t[1] for t in batch]]=vals
        if k//200!=end//200 or end==len(tasks):print(ds,end,len(tasks),torch.cuda.max_memory_allocated()/1e9)
        k=end
    np.savez(ds+'.npz',out=out,y=y,lengths=lengths)
