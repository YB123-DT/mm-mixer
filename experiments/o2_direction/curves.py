"""Paired validation trajectories. Run report.py first for protocol verification."""
import csv
import json
from pathlib import Path
import numpy as np

root = Path("results/o2_direction")
modes = ("baseline", "bi", "split")
keys = [(f,s) for f in range(1,5) for s in (0,1,42)]
scores = list(csv.DictReader((root/"scores.csv").open()))
values = []
for m in modes:
    parent = root.parent/"o2_general" if m=="baseline" else root
    for f,s in keys:
        p = parent/"runs"/f"{m}-Ses0{f}-iemocap_O2_seed{s}"
        h = json.loads((p/"history.json").read_text())
        assert [r["epoch"] for r in h]==list(range(1,101))
        v = np.array([[100*r["weighted_f1"],r["train_loss"],r["learning_rate"]] for r in h])
        ref, = [r for r in scores if (r["mode"],int(r["fold"]),int(r["seed"]))==(m,f,s)]
        assert v[:,0].argmax()+1==int(ref["epoch"]) and v[19,0]==float(ref["fixed"])
        values.append(v)
arr = np.array(values).reshape(3,12,100,3)
assert np.isfinite(arr).all() and (arr[...,2]==arr[0,0,:,2]).all()
wf,loss = arr[...,0],arr[...,1]

def save(name,rows):
    with (root/name).open("w") as out:
        w = csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

curve = []
for e in range(100):
    row = dict(epoch=e+1)
    for i,m in enumerate(modes):
        row[m] = round(wf[i,:,e].mean(),5)
        row[m+"_loss"] = round(loss[i,:,e].mean(),6)
    row["wins_vs_bi"] = int((wf[2,:,e]>wf[1,:,e]).sum())
    curve.append(row)
save("curve.csv",curve)

rows = []
def compare(label,x):
    d = (x[2]-x[1]).reshape(4,3)
    row = dict(period=label,**dict(zip(modes,x.mean(1))),delta=d.mean(),wins=int((d>0).sum()))
    row.update({f"fold{i+1}":a for i,a in enumerate(d.mean(1))})
    row.update({f"seed{s}":a for s,a in zip((0,1,42),d.mean(0))})
    rows.append(row)
    print(label,*[round(float(v),4) for v in list(row.values())[1:]])

for i,m in enumerate(modes):
    avg = wf[i].mean(0)
    print(m,"peak of mean",avg.argmax()+1,avg.max(),"median peak epoch",np.median(wf[i].argmax(1)+1))
compare("individual_peak",wf.max(2))
for lo,hi in [(1,10),(11,20),(15,25),(21,30),(31,50),(51,75),(76,100),(91,100)]:
    compare(f"{lo}-{hi}",wf[:,:,lo-1:hi].mean(2))
    print("loss",loss[:,:,lo-1:hi].mean((1,2)).round(4))
# Same five epochs for all models per pair, anchored at the ordinary BI peak.
for anchor in (1,2):
    idx = wf[anchor].argmax(1).clip(2,97)
    compare("around_"+modes[anchor],np.stack([wf[:,i,e-2:e+3].mean(1) for i,e in enumerate(idx)],axis=1))
# Match degree of fitting approximately, with no use of validation scores for selection.
for target in (.4,.3,.2,.1):
    smooth = np.stack([loss[:,:,i:i+3].mean(2) for i in range(98)],axis=2)
    if (smooth.min(2)>target).any() or (smooth.max(2)<target).any():
        continue
    idx = abs(smooth-target).argmin(2)
    window = idx[...,None]+np.arange(3)
    print('matched loss',np.take_along_axis(loss,window,axis=2).mean((1,2)).round(4))
    compare(f"loss_{target}",np.take_along_axis(wf,window,axis=2).mean(2))
save("periods.csv",rows)

def plot():
    import matplotlib.pyplot as plt
    fig,(ax,delta)=plt.subplots(2,1,figsize=(9,5.6),sharex=True,height_ratios=(2,1),layout="constrained")
    epochs=np.arange(1,101)
    for y,name,color in zip(wf,["Causal","Bidirectional","Direction gate"],["#64748b","#2563ac","#008365"]):
        ax.plot(epochs,y.mean(0),label=name,color=color,lw=1.7)
    ax.set_title("IEMOCAP   /   Four held-out sessions, three seeds each",loc="left")
    ax.set_ylabel("Validation WF1 (%)")
    ax.legend(ncol=3,frameon=False,loc="lower right")
    d=(wf[2]-wf[1]).mean(0)
    delta.bar(epochs,d,width=.87,color=np.where(d>0,"#008365","#be4f27"))
    delta.axhline(0,color="#374151",lw=.8)
    delta.set_ylabel("Gate minus bidirectional\n(percentage points)")
    delta.set_xlabel("Epoch")
    for a in (ax,delta):
        a.set_xlim(.4,100.6)
        a.set_xticks([1,10,20,30,40,50,60,70,80,90,100])
        a.grid(axis="y",alpha=.2)
        a.spines[["right","top"]].set_visible(False)
    fig.savefig(root/"trajectory.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    plot()
