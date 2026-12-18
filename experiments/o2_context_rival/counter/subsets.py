from pathlib import Path
import numpy as np
exec(Path('experiments/o2_context_rival/counter/check.py').read_text().split('for tag')[0])
pred=np.load('../mm_cross_private/private.npy')
prior=(u-mask).argmax(1)
seen=v[i,prior]>0
both=ok&(q.argmax(1)==y)&(u.argmax(1)==y)
for tag,m in [('all',i>=0),('gained',both&hit&~seen),('lost',both&~hit&seen),('unsupported',ok&~hit),('supported',ok&hit)]:
 print(tag,int(m.sum()),'correct counts full,human,placebo,restore', (pred[:,:,m]==y[m]).sum(2).tolist())
