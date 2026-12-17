"""Session 5 example and secondary annotation audit, regenerated from private predictions."""
from pathlib import Path
from subprocess import check_output
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
from matplotlib.font_manager import FontProperties
base=Path(__file__).resolve().parent
repo=base.parents[1]
fonts=[FontProperties(fname=check_output(['kpsewhich','TeXGyreTermesX-'+s+'.otf'],text=True).strip()) for s in ('Regular','Bold')]
def start(h):
    global fig,ax
    fig=plt.figure(figsize=(240/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,240),ylim=(h,0))
    ax.axis('off')
def text(x,y,s,b=0,size=9,align='left'):
    ax.text(x,y,s,fontproperties=fonts[b],fontsize=size,ha=align,va='center',color='#172737')
def box(x,y,w,h,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=4',ec='#424b51',lw=.55,fc=c))
def save(name):
    fig.savefig(repo/'paper'/name,metadata={'CreationDate':None})
    plt.close(fig)
i=list(np.load(repo.parent/'.o2_view_quality/iemocap.npz')['ids']).index('Ses05M_script03_1_M007')
data=np.load(repo.parent/'mm_cross_private/test.npz')
start(144)
box(1,1,238,39,'#e6f1df')
text(8,11,'Previous speaker',1)
text(8,27,'“Behave exquisitely.”',size=10)
box(1,44,238,37,'#e5eff8')
text(8,54,'Current speaker',1)
text(8,69,'“With the worst- with the most perfect poise?”',size=10)
for x,s in [(77,'Excited'),(137,'Neutral'),(201,'Happy')]:text(x,93,s,1,9,'center')
for y,k,l in [(110,'single','Turn only'),(131,'full','History')]:
    text(3,y,l)
    for x,j,c in [(77,4,'#b7d7f3'),(137,2,'#ffcdab'),(201,0,'#c0e1b2')]:
        v=data[k][i,j]
        ax.add_patch(Rectangle((x-25,y-8),50,16,fc='#f3f5f6'))
        ax.add_patch(Rectangle((x-25,y-8),50*v,16,fc=c))
        text(x,y,f'{100*v:.1f}%',int(j==data[k][i].argsort()[-2]),9,'center')
save('turns.pdf')
start(111)
box(1,1,238,109,'#f9fbfe')
text(8,13,'Teacher history',1)
text(96,13,'Secondary label hit rate (%)',1)
r=json.loads((base/'cross/human.json').read_text())
s=json.loads((base/'factorial/human.json').read_text())
for n,(label,v,c) in enumerate([('Original',r['full'],'#97c998'),('Reordered',s['shuffle'],'#a4c9ec'),('None',r['single'],'#d1c2ed'),('Other dialogue',r['cross'],'#f7bd96')]):
    y=34+n*21
    text(8,y,label)
    ax.add_patch(Rectangle((83,y-5),115,10,fc='#edf0f4'))
    ax.add_patch(Rectangle((83,y-5),115*v['hit']/100,10,fc=c,ec='#445565',lw=.4))
    text(231,y,f"{v['hit']:.2f}",1,9,'right')
save('history.pdf')
