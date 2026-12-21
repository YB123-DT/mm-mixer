"""Plot the fixed-pair test at a total variation cutoff of 0.05."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
lines = (root.parent / "experiments/o2_rival_pairing/transfer.txt").read_text().splitlines()
names = {"iemocap": "IEMOCAP", "meld": "MELD", "f4": "M3ED"}
def values(line):
    return list(map(float, line.split("[")[1].split("]")[0].split()))

data = {}
for i, line in enumerate(lines):
    if " 0.05 [" in line:
        assert lines[i+1].startswith("current only, interaction and CI")
        data[line.split()[0]] = (values(line)[2], *values(lines[i+1]))
assert data.keys() == names.keys()
import matplotlib.font_manager as fm
font=next(Path.home().glob('.TinyTeX/**/texgyreheros-regular.otf'))
fm.fontManager.addfont(font)
ink='#20242c'
blue,orange,purple='#1b76d2','#dc8969','#483e8c'
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'pdf.fonttype':42,'svg.fonttype':'none','font.size':9,'text.color':ink,'xtick.color':ink,'ytick.color':ink})
fig,(a,b)=plt.subplots(2,1,figsize=(3.04,3.65))
fig.subplots_adjust(left=.232,right=.97,top=.85,bottom=.07,hspace=.69)
for ax,title,lim,ticks in [(a,'(a)  Gain in pairing advantage',(-2.5,5),[-2,0,2,4]),(b,'(b)  History interaction',(-.2,7.1),[0,2,4,6])]:
 ax.set(xlim=lim,ylim=(-.5,2.5),xticks=ticks,yticks=[])
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=5,labelsize=8.5)
 ax.set_axisbelow(True)
 ax.grid(axis='x',linestyle=(0,(2,3)),color='#c7cdd4',linewidth=.55)
 ax.axvline(0,color='#58616c',lw=.8,zorder=1)
 ax.text(.36,1.32,title,ha='center',va='center',transform=ax.transAxes,fontsize=9.5)
 ax.set_yticks([2,1,0],names.values(),fontsize=8.3)
for y,key in zip([2,1,0],names):
 h,s,d,l,u=data[key]
 assert l<d<u and abs(h-s-d)<.016
 for dy,x,c,lab in [(.165,h,blue,'With history'),(-.165,s,orange,'Reply only')]:
  a.barh(y+dy,x,height=.245,color=c,label=lab if y==2 else None)
  a.text(x+(.15 if x>0 else -.15),y+dy,f'{x:+.2f}'.replace('-','−'),ha='left' if x>0 else 'right',va='center',fontsize=8.5,bbox=dict(fc='white',ec='none',pad=.2))
 b.errorbar(d,y-.10,xerr=[[d-l],[u-d]],fmt='o',color=purple,lw=1.5,capsize=3.5,ms=5)
 b.text(d,y+.11,f'+{d:.2f}',ha='center',va='bottom',fontsize=8.5,bbox=dict(fc='white',ec='none',pad=.2))
a.legend(loc='center',bbox_to_anchor=(.36,1.125),ncol=2,frameon=False,fontsize=8.5,handlelength=1.15,handletextpad=.5,columnspacing=1.25)
b.text(.36,1.125,'With history − reply only (95% CI)',ha='center',va='center',transform=b.transAxes,fontsize=8.5)
for ext in ('png','pdf','svg'):fig.savefig(root/('history_effect.'+ext),dpi=170)
