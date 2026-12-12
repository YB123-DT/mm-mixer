from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path('results/o2_training')
with (root/'trajectory.csv').open() as f:
    data=list(csv.DictReader(f))
palette=['#184e77','#ca550c','#07826d']
fig,axes=plt.subplots(3,2,figsize=(10,8),sharex=True,sharey='row')
fig.subplots_adjust(left=.12,right=.97,top=.79,bottom=.12,hspace=.24,wspace=.12)
fig.text(.12,.949,'IEMOCAP   /   What changes when rotation is enabled?',fontsize=16,weight='bold',color='#142f47')
fig.text(.12,.909,'Five-epoch averages across three seeds  •  1,623 test utterances  •  Same weights with rotation on and off',fontsize=10,color='#456076')
for col,(modes,labels,title) in enumerate([
    (['rot32','rot16','rot8'],['32','16','8'],'Dialogues per batch'),
    (['rot32','fast32','init32'],['Default','Angle LR ×10','Init SD 3°'],'Angle settings at batch 32')]):
    axes[0,col].set_title(title,loc='left',pad=36,fontsize=12,weight='bold')
    axes[0,col].legend([Line2D([0],[0],color=c,lw=2.4) for c in palette],labels,loc='lower left',bbox_to_anchor=(0,1.02),borderaxespad=0,frameon=False,ncol=3,fontsize=9,columnspacing=1.2)
    for row,(metric,label) in enumerate([('degrees','Mean |angle| (°)'),('flips','Changed predictions'),('delta_off','WF1 on − off (pp)')]):
        ax=axes[row,col]
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#dce6eb')
        ax.tick_params(length=0,pad=6,colors='#456076')
        if not col:
            ax.set_ylabel(label,labelpad=10)
        if row==2:
            ax.axhline(0,color='#506c7b',ls='--',lw=1)
            ax.set_xlabel('Epoch')
        else:
            ax.set_ylim(bottom=0,auto=True)
        for m,c in zip(modes,palette):
            a=np.array([float(d[metric]) for d in data if d['mode']==m]).reshape(3,20,5)
            ax.plot(np.arange(3,100,5),a.mean(axis=(0,2)),color=c,lw=2)
        ax.set_xlim(0,100)
fig.text(.12,.028,'Positive WF1 differences favor rotation. Points within each curve reuse the same dialogues.',fontsize=9,color='#456076')
fig.savefig(root/'curves.png',dpi=160)
