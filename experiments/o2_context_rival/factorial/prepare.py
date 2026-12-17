from pathlib import Path
import os,torch,json,shutil,sys
here=Path.cwd()
prev=here.parent/'O2_ContextRival_1217'
os.chdir(prev)
sys.argv=['audit.py','audit']
src=Path('audit_gpu.py').read_text().split("    torch.testing.assert_close(full[:,first]")[0]
assert 'shuffled=torch.cat' in src
exec(src+'''    torch.testing.assert_close(full[:,first],shuffled[:,first],atol=2e-6,rtol=1e-5)
    if split=="train": shuffled_train=shuffled.mean(0)
    else: torch.save(shuffled.mean(0),here/"shuffle_test.pt")
''')
full,single,y,first=data['train']
p,labels=zip(*bank.values())
q=torch.cat(p)
assert torch.equal(y,torch.cat(labels))
torch.testing.assert_close(full.mean(0),q,atol=2e-6,rtol=1e-5)
a=q.gather(1,y[:,None])
other=torch.where(~torch.nn.functional.one_hot(y,6).bool())[1].reshape(len(y),5)
def swap(mass,order):
    sorted_mass=mass.gather(1,other).sort(descending=True).values
    idx=other.gather(1,order.gather(1,other).argsort(descending=True,stable=True))
    result=mass.scatter(1,idx,sorted_mass)
    assert torch.equal(result.sort(1).values,mass.sort(1).values)
    return result
base=torch.load(prev/'iemocap.pt',weights_only=False,map_location='cpu')
single_q=torch.cat([base[k][0] for k in bank])
assert torch.equal(single_q.gather(1,y[:,None]),a)
for mode,tgt in [('order',swap(q,single.mean(0))),('shape',swap(single_q,q)),('shuffle',((1-a)*rivals(shuffled_train,y)).float().scatter(1,y[:,None],a))]:
    dest=here.parent/('O2_HistFact_1217_'+mode)
    dest.mkdir()
    assert torch.equal(tgt.gather(1,y[:,None]),a) and tgt.min()>=0
    torch.testing.assert_close(tgt.sum(1),torch.ones(len(y)))
    torch.testing.assert_close(tgt[first],q[first],atol=2e-6,rtol=1e-5)
    torch.save(dict(zip(bank,zip(tgt.split(list(map(len,labels))),labels))),dest/'iemocap.pt')
    meta=kd.read(prev/'iemocap.json')
    meta.update(control=mode,cache=kd.digest(dest/'iemocap.pt'))
    (dest/'iemocap.json').write_text(json.dumps(meta))
    for f in ['run.py','env.sh','train.sh']:shutil.copy2(prev/f,dest/f)
    (dest/'prep.log').write_text('verified\n')
    print(mode,meta['cache'])
