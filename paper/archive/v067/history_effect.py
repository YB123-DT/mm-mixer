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
ink = "#19364a"
plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "text.color": ink, "xtick.color": ink, "ytick.color": ink})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.35, 1.94))
fig.subplots_adjust(left=.116, right=.985, bottom=.25, top=.75, wspace=.19)
for ax, title, limits, ticks in [
    (a, "(a)  Gain in pairing advantage", (-2.5, 5), [-2, 0, 2, 4]),
    (b, "(b)  History interaction", (-.4, 7.4), [0, 2, 4, 6])]:
    ax.set_title(title, fontsize=9.5, weight="bold", pad=18)
    ax.set(xlim=limits, ylim=(-.5, 2.5), xticks=ticks, yticks=[])
    ax.set_xlabel("Percentage points", color=ink, labelpad=2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d9e2e9", linewidth=.6)
    ax.axvline(0, color="#5d7080", lw=.9, zorder=0)
a.set_yticks([2,1,0], names.values())
for y, key in zip([2,1,0], names):
    hist, alone, diff, lo, hi = data[key]
    assert lo < diff < hi and abs(hist-alone-diff) < .016
    for offset, v, color, label in [(.17,hist,"#73add2","With history"),(-.17,alone,"#efa868","Reply only")]:
        a.barh(y+offset, v, height=.27, color=color, label=label if y==2 else None)
        a.text(v+(.1 if v>=0 else -.1),y+offset,f"{v:+.2f}".replace("-","−"),
               va="center", ha="left" if v>=0 else "right", fontsize=8)
    b.errorbar(diff,y,xerr=[[diff-lo],[hi-diff]],fmt="o",color="#187566",lw=1.6,capsize=3,ms=5)
    b.text(diff,y+.16,f"+{diff:.2f}",ha="center",fontsize=8,weight="bold")
a.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2,frameon=False,fontsize=8,
         handlelength=1.1,handletextpad=.4,columnspacing=1,borderaxespad=0)
b.text(.5,1.065,"With history − reply only  (95% CI)",transform=b.transAxes,ha="center",fontsize=8)
for ext in ["pdf","svg","png"]:
    fig.savefig(root / ("history_effect."+ext),dpi=165)
