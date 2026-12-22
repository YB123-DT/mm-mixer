import torch,json,numpy as np,transformers,string
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
path='/data2/yb/models/Qwen2.5-7B-Instruct'
print(torch.__version__,transformers.__version__,torch.cuda.get_device_name())
torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained(path,padding_side='left')
model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
for ds in ('f4','iemocap'):
    labels=('Happy Neutral Sad Disgust Anger Fear Surprise' if ds=='f4' else 'Happy Sad Neutral Angry Excited Frustrated').split()
    data,lengths,y=json.load(open(ds+'.json'))
    if ds=='f4':
        ann=json.load(open('/data2/yb/datasets/M3ED/official/annotation.json'))
        dialogs=[list(ann[k.rsplit('_',1)[0]][k]['Dialog'].values()) for k in data]
        assert list(map(len,dialogs))==lengths
        turns=[t for dialog in dialogs for t in dialog]
        assert [labels.index(t['EmoAnnotation']['final_main_emo']) for t in turns]==y
        data=[[t['Speaker'],t['Text']] for t in turns]
    letters=string.ascii_uppercase[:len(labels)]
    ids=[tok.encode(c,add_special_tokens=False) for c in letters]
    assert all(len(v)==1 for v in ids)
    opts=' '.join(c+'='+name for c,name in zip(letters,labels))
    tasks=[]
    for start,n in zip(np.cumsum([0]+lengths),lengths):
        history=[]
        for i in range(start,start+n):
            sp,txt=data[i]
            history.append('Speaker '+sp+': '+txt)
            for mode,lines in enumerate((history,history[-1:])):
                msg='Identify the emotion of the speaker in the last utterance. Use only the dialogue shown. Choose exactly one letter.\n'+opts+'\n'+'\n'.join(lines)+'\nAnswer with the letter only.'
                seq=tok.apply_chat_template([dict(role='user',content=msg)],add_generation_prompt=True,tokenize=True)
                tasks.append((len(seq),i,mode,seq))
    tasks.sort()
    print(ds,len(tasks),tasks[-1][0])
    out=np.zeros((2,len(y),len(labels)))
    k=0
    while k<len(tasks):
        end=k+1
        while end<len(tasks) and (end-k+1)*tasks[end][0]<=4096:end+=1
        batch=tasks[k:end]
        x=tok.pad({'input_ids':[t[-1] for t in batch]},return_tensors='pt').to('cuda')
        with torch.inference_mode():
            h=model.model(**x,use_cache=False).last_hidden_state[:,-1]
            logits=h.float()@model.lm_head.weight[[v[0] for v in ids]].float().T
        out[[t[2] for t in batch],[t[1] for t in batch]]=logits.softmax(-1).cpu().numpy()
        if k//500!=end//500 or end==len(tasks):print(ds,end,torch.cuda.max_memory_allocated()/1e9)
        k=end
    assert np.allclose(out.sum(-1),1)
    first=np.cumsum([0]+lengths[:-1])
    print('first',np.abs(out[0,first]-out[1,first]).max())
    np.savez(ds+'.npz',p=out[0],s=out[1],y=y,lengths=lengths)
