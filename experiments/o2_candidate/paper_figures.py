"""Rebuild the conceptual example and the two empirical figures for Main.tex."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "DejaVu Sans",
                      "text.color": "#1b3248", "axes.labelcolor": "#1b3248",
                      "xtick.color": "#435569", "ytick.color": "#1b3248"})
blue, orange, grey = "#265e86", "#b75122", "#778799"


def rows(path):
    with (ROOT / "results" / path).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(ROOT / "paper" / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def example():
    fig = plt.figure(figsize=(3.28, 1.96))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 236), ylim=(0, 141))
    ax.axis("off")
    for x, context, cue, rival in [(1, "“You got the part!”", "Rising pitch", "Excited"),
                                   (121, "“I saved you a seat.”", "A gentle smile", "Neutral")]:
        ax.add_patch(FancyBboxPatch((x+2, 68), 110, 69, boxstyle="round,pad=1,rounding_size=5",
                                    facecolor="#eef4f8", edgecolor="none"))
        def line(y, s, **kw):
            ax.text(x+57, y, s, ha="center", va="center", **kw)
        line(124, context)
        line(102, "“Oh, thank you!”", weight="bold", fontsize=9)
        line(80, cue, style="italic", color=blue)
        line(55, "Label: Happy", weight="bold")
        for y, name, p, color in [(34, "Happy", .8, blue), (14, rival, .2, orange)]:
            ax.text(x+2, y, name, va="center", color=color, weight="bold")
            ax.barh(y, 48, height=7, left=x+44, color="#e7ebef")
            ax.barh(y, 48*p, height=7, left=x+44, color=color)
            ax.text(x+114, y, f"{p:.0%}", fontsize=7.5, ha="right", va="center")
    save(fig, "turns")


def plot_frame(height, bottom, labels, ticks):
    fig = plt.figure(figsize=(3.28, height))
    ax = fig.add_axes([.247, bottom, .695, .83-bottom])
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(ticks)
    ax.tick_params(length=0, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce3e8", lw=.6)
    return fig, ax


def agreement():
    data = [r for r in rows("o2_kd_consensus/summary.csv")
            if r["dataset"] == "iemocap" and r["group"].startswith("label_")]
    assert len(data) == 6
    data.sort(key=lambda r: float(r["common_pct"])-float(r["shuffled_pct"]))
    fig, ax = plot_frame(1.91, .25, [r["group"][6:].title() for r in data], range(0,101,25))
    for i, row in enumerate(data):
        a, b = float(row["shuffled_pct"]), float(row["common_pct"])
        ax.plot([a,b], [i,i], lw=1.6, color="#b7c9d5")
        ax.plot(a, i, "o", ms=4.4, mec=grey, mfc="white", label="Within class" if not i else None)
        ax.plot(b, i, "D", ms=4, color=blue, label="Same turn" if not i else None)
    ax.set(xlim=(-3,103), ylim=(-.5,5.5), xlabel="Three-teacher agreement (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(.39,1), ncol=2, frameon=False, handletextpad=.15)
    save(fig, "agreement")


def paired():
    data = {(r["dataset"], r["mode"], int(r["seed"])): float(r["wf1"])
            for r in rows("o2_candidate/peaks.csv")}
    fig, ax = plot_frame(1.53, .30, ["MELD","IEMOCAP"], range(4))
    for j, (seed, marker, color) in enumerate([(0,"o",blue),(1,"s",orange),(42,"^",grey)]):
        delta = [data[d,"K4",seed]-data[d,"K5",seed] for d in ["meld","iemocap"]]
        ax.scatter(delta, [v+.24*(1-j) for v in (0,1)], c=color, marker=marker, s=20, label=f"Seed {seed}")
    ax.set(xlim=(-.1,3.15), ylim=(-.48,1.48), xlabel="WF1 gain over random (points)")
    ax.legend(loc="lower center", bbox_to_anchor=(.36,1), ncol=3, frameon=False,
              handletextpad=.05, columnspacing=.65, borderaxespad=0)
    save(fig, "paired")


if __name__ == "__main__":
    example()
    agreement()
    paired()
