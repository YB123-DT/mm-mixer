"""Run from repository root. Private inputs stay outside git."""
import numpy as np
from pathlib import Path
exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
a=np.load('../mm_cross_private/teachers.npz')
ref=np.load(private/'iemocap.npz')
p,s,y,first=[a[k] for k in ('p','s','y','f')]
np.testing.assert_array_equal(y,ref['y'])
np.testing.assert_allclose(p[2],ref['tav'],atol=2e-6)
ids=ref['ids']
doc=first.cumsum()-1
assert np.array_equal(np.bincount(doc),ref['lengths'])
q=p.mean(0)
u=s.mean(0)
mask=np.eye(6)[y]
i=np.arange(len(y))
j=(q-mask).argmax(1)
v=iem(ids,y)*(1-mask)
ok=(v.sum(1)>0)&~first
assert ok.sum()==1121
hit=v[i,j]>0
agree=((p-mask).argmax(2)==j).all(0)
correct=(p.argmax(2)==y).all(0)
gain=q[i,j]/(q*(1-mask)).sum(1)-u[i,j]/(u*(1-mask)).sum(1)
h=-(q*np.log(q.clip(1e-30))).sum(1)
for tag,m in [('substantial',ok&agree&correct&(q[i,j]>=.1)),('eligible',ok),('consensus',ok&agree),('strict',ok&agree&correct),('strict_single_correct',ok&agree&correct&(u.argmax(1)==y))]:
 print(tag,m.sum(),hit[m].sum(),np.round(hit[m].mean(),4))
 if tag in ('eligible','consensus'):continue
 ix=i[m]
 l,r=np.triu_indices(len(ix),1)
 l,r=ix[l],ix[r]
 tv=abs(q[l]-q[r]).sum(1)/2
 keep=(doc[l]!=doc[r])&(y[l]==y[r])&(j[l]==j[r])&(tv<=.05)&(abs(h[l]-h[r])<=.05)
 pairs=sorted(zip(tv[keep],l[keep],r[keep]))
 used=set()
 matched=[]
 for dist,b,c in pairs:
    if b in used or c in used:continue
    used.update([b,c])
    matched.append((b,c))
 print('matched',len(matched),'discordant',sum(hit[b]!=hit[c] for b,c in matched))
 wins=[]
 for b,c in matched:
    if hit[b]==hit[c]:continue
    if hit[c]:b,c=c,b
    wins.append(gain[b]-gain[c])
    if len(wins)<=2:
        for k in (b,c):print(ids[k],codes[y[k]],codes[j[k]],q[k].round(4),v[k],round(gain[k],4))
 print('gain higher on supported',sum(np.array(wins)>0),len(wins),'mean delta',np.mean(wins))
previous=(u-mask).argmax(1)
prior_hit=v[i,previous]>0
for name,m in [('both_correct',ok&(q.argmax(1)==y)&(u.argmax(1)==y)),('strict',ok&agree&correct&(u.argmax(1)==y))]:
    change=m&(previous!=j)
    print(name,m.sum(),'changed',change.sum(),'gained',(change&hit&~prior_hit).sum(),'lost',(change&~hit&prior_hit).sum(),'both',(change&hit&prior_hit).sum(),'neither',(change&~hit&~prior_hit).sum())
    for k in i[change&~hit&prior_hit][:2]:
        print('lost',ids[k],codes[y[k]],codes[previous[k]],codes[j[k]],u[k].round(3),q[k].round(3))
