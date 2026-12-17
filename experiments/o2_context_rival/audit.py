from pathlib import Path
exec(Path('run.py').read_text().split('data={}')[0])
data=torch.load(root/'diag.pt',weights_only=True)
for model in models:
    model.cuda()
gen=torch.Generator().manual_seed(42)
out={}
for split,(full,single,y,first) in data.items():
    items=[]
    for b in kd.loader(cfg,split):
        for i,t in torch.nonzero(b['umask']).tolist():
            sp=b['qmask'][i,:t+1].argmax(-1)
            idx=torch.arange(t+1)
            for u in sp.unique():
                pos=torch.where(sp[:t]==u)[0]
                idx[pos]=pos[torch.randperm(len(pos),generator=gen)]
            assert idx[-1]==t and torch.equal(sp[idx],sp)
            items.append({k:b[k][i,idx] for k in fields})
    chunks=[]
    for j in range(0,len(items),64):
        batch={k:torch.nn.utils.rnn.pad_sequence([r[k] for r in items[j:j+64]],batch_first=True) for k in fields}
        chunks.append(predict({k:v.cuda() for k,v in batch.items()}).cpu()[:,batch['umask'].sum(1).cumsum(0)-1])
    shuffled=torch.cat(chunks,1)
    torch.testing.assert_close(full[:,first],shuffled[:,first],atol=2e-6,rtol=1e-5)
    p=full.mean(0)
    for name,q in [('single',single),('shuffle',shuffled)]:
        s=q.mean(0)
        mask=~first
        res=score(p,s,y,mask)
        res['individual_flip']=[score(a,b,y,mask)['flip'] for a,b in zip(full,q)]
        res['high_conf']=score(p,s,y,mask&(p.max(1).values>=.75))
        res['same_top1']=score(p,s,y,mask&(p.argmax(1)==s.argmax(1)))
        res['full_correct']=score(p,s,y,mask&(p.argmax(1)==y))
        res['top1_flip']=100*(p.argmax(1)!=s.argmax(1))[mask].double().mean().item()
        out[split+'_'+name]=res
        print(split,name,res['n'],res['flip'],res['js'],flush=True)
(root/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
